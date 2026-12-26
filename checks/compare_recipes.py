"""Compare adapters with real trainer converters and Qwen image preprocessors on CPU."""

import argparse
import copy
import json
import runpy
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import yaml
from datasets import Dataset, disable_progress_bars
from llamafactory.data.converter import get_dataset_converter
from llamafactory.data.mm_plugin import Qwen2VLPlugin, Qwen3VLPlugin
from llamafactory.data.parser import get_dataset_list
from PIL import Image
from qwen_vl_utils import fetch_image
from swift.dataset.preprocessor.core import AutoPreprocessor, RowPreprocessor
from swift.template.base import Template
from swift.template.vision_utils import rescale_image
from transformers import Qwen2VLImageProcessor

from qwen_vl_preflight.profiles import measure
from qwen_vl_preflight.recipes import load_recipe
from qwen_vl_preflight.records import image_sizes, read_rows
from qwen_vl_preflight.training_rows import training_row

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "recipes"


def factory_reference(root, cfg, rows, model, processor):
    attr = get_dataset_list([cfg["dataset"]], str(root / "data"))[0]
    converter = get_dataset_converter(
        attr.formatting, attr, SimpleNamespace(media_dir=str(root / "images"))
    )
    plugin_class = Qwen3VLPlugin if model == "qwen3-vl" else Qwen2VLPlugin
    plugin = plugin_class(
        image_token="<|image_pad|>", video_token="<|video_pad|>", audio_token=None
    )
    settings = SimpleNamespace(
        image_processor=processor,
        image_max_pixels=cfg["image_max_pixels"],
        image_min_pixels=cfg["image_min_pixels"],
    )
    for row in rows:
        converted = converter(row)
        dialog = converted["_prompt"] + converted["_response"]
        if converted["_system"]:
            dialog.insert(0, {"role": "system", "content": converted["_system"]})
        paths = converted["_images"]
        features = plugin._get_mm_inputs(paths, [], [], settings)
        yield dialog, list(map(Path, paths)), features["image_grid_thw"]


def swift_reference(root, cfg, rows, processor):
    convert = AutoPreprocessor(columns=cfg.get("columns"))
    # Exercise the in-memory batch converter directly. No Arrow storage or cache.
    renamed = RowPreprocessor.safe_rename_columns(Dataset.from_list(rows), convert.columns)
    preprocessor = convert._get_preprocessor(renamed)
    batch = preprocessor.batched_preprocess(
        renamed.to_dict(), strict=True, ignore_max_length_error=False
    )
    dataset = RowPreprocessor.batched_to_rows(batch)
    factor = processor.patch_size * 2
    options = cfg["model_kwargs"]
    for row in dataset:
        paths = [root / item["path"] for item in row["images"]]
        dialog = row["messages"]
        inputs = SimpleNamespace(messages=dialog, system=None, images=paths, videos=[], audios=[])
        Template._add_default_tags(inputs)
        images = []
        for path in paths:
            with Image.open(path) as image:
                source = rescale_image(image, cfg["max_pixels"])
                images.append(
                    fetch_image(
                        {
                            "image": source,
                            "min_pixels": options["image_min_token_num"] * factor**2,
                            "max_pixels": options["image_max_token_num"] * factor**2,
                        },
                        image_patch_size=processor.patch_size,
                    )
                )
        features = processor(images, return_tensors="pt", do_resize=False)
        yield dialog, paths, features["image_grid_thw"]


def plain(messages):
    return [
        (m["role"], "".join("<image>" if b["type"] == "image" else b["text"] for b in m["content"]))
        for m in messages
    ]


def run_case(root, model, name):
    factory = name != "swift"
    cfg = yaml.safe_load(
        (root / ("factory.yaml" if factory else "swift.json")).read_text(encoding="utf-8")
    )
    if factory:
        cfg["dataset"] = name
    config = root / "example.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    args = SimpleNamespace(
        workdir=root,
        root=None,
        dataset=None,
        model=model,
        llamafactory=config if factory else None,
        ms_swift=None if factory else config,
    )
    recipe = load_recipe(args)
    # Row 6 has a deliberate missing file. The second factory error has excess tags.
    rows = [(n, row) for n, row in read_rows(recipe.source) if n <= 5 or (not factory and n == 7)]
    patch, floor, ceiling = (16, 65536, 16777216) if model == "qwen3-vl" else (14, 3136, 12845056)
    processor = Qwen2VLImageProcessor(
        patch_size=patch, merge_size=2, min_pixels=floor, max_pixels=ceiling
    )
    data = copy.deepcopy([row for _, row in rows])
    reference = (
        factory_reference(root, cfg, data, model, processor)
        if factory
        else swift_reference(root, cfg, data, processor)
    )
    expected = list(reference)
    assert len(expected) == len(rows)
    for (n, row), (dialog, paths, grid) in zip(rows, expected):
        messages, names, flags = training_row(row, recipe)
        assert plain(messages) == [(m["role"], m["content"]) for m in dialog], (name, n)
        assert [recipe.root / p for p in names] == paths, (name, n)
        sizes = image_sizes(names, recipe.root)
        result = measure(sizes, model, recipe.minimum, recipe.maximum, None, recipe=recipe)
        actual = [
            [im["resized_width"], im["resized_height"], im["tokens"]] for im in result["images"]
        ]
        target = [[w * patch, h * patch, t * h * w // 4] for t, h, w in grid.tolist()]
        assert actual == target, (name, n, actual, target)
        yield {
            "dataset": name,
            "row": n,
            "model": model,
            "turns": len(dialog),
            "flags": flags,
            "images": target,
            "visual_tokens": result["image_tokens"],
        }


def main():
    make_images = runpy.run_path(str(EXAMPLES / "make_images.py"))["make_images"]
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    disable_progress_bars()
    versions = {
        key: version(key)
        for key in [
            "llamafactory",
            "ms-swift",
            "qwen-vl-utils",
            "transformers",
            "torch",
            "torchvision",
            "datasets",
        ]
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "recipes"
        shutil.copytree(EXAMPLES, root, ignore=shutil.ignore_patterns("images", "__pycache__"))
        make_images(root)
        cases = [
            case
            for model in ("qwen3-vl", "qwen2.5-vl")
            for name in ("comparisons", "instructions", "swift")
            for case in run_case(root, model, name)
        ]
    counts = {
        "conversations": len(cases),
        "image_occurrences": sum(len(c["images"]) for c in cases),
    }
    output = {
        "versions": versions,
        "matched": counts,
        "image_columns": ["width", "height", "visual_tokens"],
        "cases": cases,
    }
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
