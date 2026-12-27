"""Record real CPU encoder lengths, shifted labels and visual markers, without weights."""

import copy
import json
import sys
import tempfile
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

from check_labels import MODELS, STRATEGIES, compare, prepare, samples
from fetch_tokenizers import REVISIONS
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.data.template import TEMPLATES
from PIL import Image
from swift.template import get_template
from swift.template.base import MaxLengthError
from transformers import (
    AutoTokenizer,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

LIMITS = [1, 16, 64, 128, 384, 1024, 1150, 1160, 1163, 1532, 1533, 2048]


def encoder(folder, model, strategy):
    q3 = model == "qwen3-vl"
    patch = 16 if q3 else 14
    size = (2 * patch) ** 2
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    processor = (Qwen3VLProcessor if q3 else Qwen2_5_VLProcessor)(
        image_processor=Qwen2VLImageProcessor(
            patch_size=patch,
            merge_size=2,
            min_pixels=65536 if q3 else 3136,
            max_pixels=16384 * size,
        ),
        video_processor=(Qwen3VLVideoProcessor if q3 else Qwen2VLVideoProcessor)(),
        tokenizer=tok,
        chat_template=json.loads((folder / "chat_template.json").read_text(encoding="utf-8"))[
            "chat_template"
        ],
    )
    if strategy == "turn_budget":
        processor.image_max_pixels, processor.image_min_pixels = 589824, 1024
        args = SimpleNamespace(train_on_prompt=False, mask_history=False)
        template = TEMPLATES["qwen3_vl_nothink" if q3 else "qwen2_vl"]
        sft = SupervisedDatasetProcessor(
            template=copy.deepcopy(template), tokenizer=tok, processor=processor, data_args=args
        )

        def encode(turns, images, limit):
            args.cutoff_len = limit
            return sft._encode_data_example(turns[:-1], turns[-1:], None, "", images, [], [])
    else:
        processor.model_info = SimpleNamespace(
            config=None, task_type="causal_lm", max_model_len=131072, model_dir=str(folder)
        )
        processor.model_meta = SimpleNamespace(is_multimodal=True)
        swift = get_template(
            processor,
            template_type="qwen3_vl" if q3 else "qwen2_5_vl",
            max_length=131072,
            truncation_strategy="raise" if strategy == "delete" else strategy,
            max_pixels=589824,
        )
        swift.set_mode("train")

        def encode(turns, images, limit):
            swift.max_length = limit
            inputs = {
                "messages": copy.deepcopy(turns),
                "images": images.copy(),
                "chat_template_kwargs": {"min_pixels": 4 * size, "max_pixels": 1024 * size},
            }
            data = swift.encode(inputs)
            return data["input_ids"], data["labels"]

    return encode


def measure(root, encode, texts, paths):
    turns = [{"role": ("user", "assistant")[i % 2], "content": s} for i, s in enumerate(texts)]
    images = []
    for path in paths:
        with Image.open(root / "images" / path) as image:
            images.append(image.convert("RGB"))
    full, targets = encode(turns, images, 131072)
    # The two pinned tokenizers share these image-pad, vision-start and vision-end IDs.
    pad, start, end = 151655, 151652, 151653
    visual = [len(list(run)) for key, run in groupby(full) if key == pad]
    assert len(visual) == len(images) and len(full) == len(targets)
    before = [len(full), sum(x != -100 for x in targets[1:]), visual]
    after = []
    for limit in LIMITS:
        try:
            ids, labels = encode(turns, images, limit)
        except MaxLengthError:
            after.append([None, None, [], 0, 0])
            continue
        assert len(ids) == len(labels)
        # Both policies keep pads in order. Swift protects every pad, even if the
        # intervening delimiters disappear. Factory keeps a prefix of all pads.
        remaining = ids.count(pad)
        kept = []
        for n in visual:
            kept.append(min(n, remaining))
            remaining -= kept[-1]
        assert remaining == 0
        after.append(
            [len(ids), sum(x != -100 for x in labels[1:]), kept, ids.count(start), ids.count(end)]
        )
    return {"before": before, "after": after}


def record(tokenizers, out):
    cases = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "recipes"
        prepare(root)
        for model, name in MODELS.items():
            cases[model] = {}
            for strategy in STRATEGIES:
                encode = encoder(tokenizers / name, model, strategy)
                cases[model][strategy] = [measure(root, encode, *sample) for sample in samples()]
                print(model, strategy, flush=True)
    results = [
        item
        for group in cases.values()
        for dataset in group.values()
        for row in dataset
        for item in row["after"]
    ]
    ref = {
        "versions": {
            k: version(k)
            for k in (
                "llamafactory",
                "ms-swift",
                "qwen-vl-utils",
                "transformers",
                "torch",
                "torchvision",
            )
        },
        "revisions": REVISIONS,
        "summary": {
            "scenarios": len(results),
            "dropped": sum(r[0] is None for r in results),
            "retained_without_labels": sum(r[1] == 0 for r in results),
        },
        "before_columns": ["length", "labels", "pads_per_image"],
        "after_columns": ["length", "labels", "pads_per_image", "vision_starts", "vision_ends"],
        "limits": LIMITS,
        "cases": cases,
    }
    # One line per sample with the list of limit outcomes in LIMITS order.
    text = json.dumps(ref, indent=2)
    for group in cases.values():
        for dataset in group.values():
            for sample in dataset:
                multiline = json.dumps(sample, indent=2).replace("\n", "\n        ")
                text = text.replace(multiline, json.dumps(sample))
    out.write_text(text + "\n", encoding="utf-8")
    print(ref["summary"])
    compare(tokenizers, out)


if __name__ == "__main__":
    record(Path(sys.argv[1]), Path(sys.argv[2]))
