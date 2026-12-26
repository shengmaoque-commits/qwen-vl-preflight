"""Verify image expansion against HF processors with a local marker-only tokenizer."""

import argparse
import json
from pathlib import Path

import transformers
from PIL import Image
from tokenizers import Tokenizer, models
from transformers import (
    CLIPImageProcessor,
    GotOcr2ImageProcessorFast,
    InternVLProcessor,
    InternVLVideoProcessor,
    LlavaProcessor,
    PreTrainedTokenizerFast,
)

from qwen_vl_preflight.profiles import measure


def processors():
    markers = {
        "image_token": "<image>",
        "context_image_token": "<IMG_CONTEXT>",
        "start_image_token": "<img>",
        "end_image_token": "</img>",
        "video_token": "<video>",
    }
    vocab = {v: i for i, v in enumerate(["[UNK]", *markers.values()])}
    lexer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=lexer, extra_special_tokens=markers)
    clip = CLIPImageProcessor(size={"shortest_edge": 336}, crop_size={"width": 336, "height": 336})
    yield (
        "llava-1.5",
        LlavaProcessor(
            image_processor=clip,
            tokenizer=tokenizer,
            patch_size=14,
            vision_feature_select_strategy="default",
            num_additional_image_tokens=1,
        ),
    )
    yield (
        "internvl3-hf",
        InternVLProcessor(
            image_processor=GotOcr2ImageProcessorFast(
                size={"width": 448, "height": 448},
                min_patches=1,
                max_patches=12,
                crop_to_patches=False,
            ),
            tokenizer=tokenizer,
            video_processor=InternVLVideoProcessor(),
            image_seq_length=256,
        ),
    )


def compare():
    cases = []
    for model, processor in processors():
        for size in [
            (32, 37),
            (336, 336),
            (800, 800),
            (1024, 1024),
            (801, 411),
            (400, 800),
            (620, 250),
            (1536, 256),
            (2304, 160),
            (311, 901),
        ]:
            result = processor(
                images=[Image.new("RGB", size)],
                text=[processor.image_token],
                add_special_tokens=False,
                return_tensors="pt",
            )
            ids = result.input_ids[0].tolist()
            actual = ids.count(processor.image_token_id)
            budget = measure([size], model, None, None, None)
            assert actual == budget["image_tokens"], (model, size, actual, budget)
            assert len(ids) == budget["minimum_length"], (model, size, len(ids), budget)
            cases.append(
                {"model": model, "size": size, "image_tokens": actual, "minimum_length": len(ids)}
            )
    return {"transformers": transformers.__version__, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    data = compare()
    parser.parse_args().out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Matched {len(data['cases'])} visual token counts and marker-inclusive lengths.")
