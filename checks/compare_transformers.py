"""Independent CPU check against actual HF preprocessing, without model weights."""

import argparse
import json
from itertools import groupby
from pathlib import Path

from PIL import Image
from transformers import (
    AutoTokenizer,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from qwen_vl_preflight.budget import LocalChat, classify, estimate
from qwen_vl_preflight.records import normalize

FAMILIES = {
    "qwen3-vl": ("Qwen3-VL-2B-Instruct", 16, 65536, Qwen3VLProcessor, Qwen3VLVideoProcessor),
    "qwen2.5-vl": ("Qwen2.5-VL-3B-Instruct", 14, 3136, Qwen2_5_VLProcessor, Qwen2VLVideoProcessor),
}


def examples():
    yield "demo", [(1024, 1024)] * 2, "Compare these <image> and <image>."
    yield "odd", [(801, 411)], "What is in <image>?"
    yield "tiny", [(19, 21)], "<image> Small."
    yield "wide", [(2051, 71)], "<image> Wide."
    yield "rounded", [(336, 304)], "Tie <image>."
    yield "mixed", [(400, 800), (620, 250), (64, 71)], "图一<image>图二<image>图三<image>。"
    yield "adjacent", [(773, 831), (1024, 768)], "<image><image> Compare."


def image_ranges(ids, image_id):
    offset = 0
    spans = []
    for token, group in groupby(ids):
        size = sum(1 for _ in group)
        if token == image_id:
            spans.append([offset, offset + size])
        offset += size
    return spans


def check(folder, family):
    model, patch, minimum, processor_class, video_class = FAMILIES[family]
    source = folder / model
    tokenizer = AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )
    template = json.loads((source / "chat_template.json").read_text(encoding="utf-8"))[
        "chat_template"
    ]
    counter = LocalChat(source, family)
    rows = []
    for maximum in (1048576, 262144):
        image_processor = Qwen2VLImageProcessor(
            patch_size=patch, merge_size=2, min_pixels=minimum, max_pixels=maximum
        )
        processor = processor_class(
            image_processor=image_processor,
            video_processor=video_class(),
            tokenizer=tokenizer,
            chat_template=template,
        )
        for name, sizes, prompt in examples():
            example = {
                "images": ["x.png"] * len(sizes),
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "Done."},
                ],
            }
            messages, _ = normalize(example)
            layout = counter.layout(messages, len(sizes))
            guess = estimate(sizes, patch * 2, minimum, maximum, layout)

            # Separately construct typed blocks for the HF reference, independently of normalize().
            blocks = []
            for i, text in enumerate(prompt.split("<image>")):
                if i:
                    blocks.append({"type": "image"})
                if text:
                    blocks.append({"type": "text", "text": text})
            turns = [{"role": "user", "content": blocks}, {"role": "assistant", "content": "Done."}]
            rendered = processor.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=False
            )
            actual = processor(
                text=[rendered],
                images=[Image.new("RGB", size) for size in sizes],
                return_tensors="np",
            )
            ids = actual.input_ids[0].tolist()
            spans = image_ranges(ids, processor.image_token_id)
            predicted = [[im["pad_start"], im["pad_end"]] for im in guess["images"]]
            assert len(ids) == guess["sequence_length"], (model, name, maximum, len(ids), guess)
            assert spans == predicted, (model, name, maximum, spans, predicted)
            for i, (start, end) in enumerate(spans, 1):
                assert classify(guess, start) == ("lost_image", i)
                assert classify(guess, end - 1) == ("split_image", i)
                assert classify(guess, end) == ("missing_vision_end", i)
            assert classify(guess, len(ids)) == ("fits", None)
            rows.append(
                {
                    "case": name,
                    "max_pixels": maximum,
                    "min_pixels": minimum,
                    "reference_length": len(ids),
                    "predicted_length": guess["sequence_length"],
                    "reference_spans": spans,
                    "predicted_spans": predicted,
                }
            )
    return {"model": model, "input_versions": counter.info, "cases": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, help="Parent of the two local tokenizer directories")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = {family: check(args.folder, family) for family in FAMILIES}
    with args.output.open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
        fp.write("\n")
    for family, group in report.items():
        spans = sum(len(row["reference_spans"]) for row in group["cases"])
        print(f"{family} matched {len(group['cases'])} sequences and {spans} image spans")


if __name__ == "__main__":
    main()
