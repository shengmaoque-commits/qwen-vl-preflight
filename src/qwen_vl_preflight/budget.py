"""Sequence accounting for a single, unpadded, right-truncated image chat."""

import hashlib
import json
import math

from .records import Problem

STRIDES = {"qwen2.5-vl": 28, "qwen3-vl": 32}
MARKERS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")


def grid(width, height, stride, minimum, maximum, *, swift=False):
    """Calculate the merged image grid for the pinned Transformers resize policy."""
    if min(width, height) <= 0 or max(width, height) > 200 * min(width, height):
        raise Problem("aspect_ratio")
    cols, rows = round(width / stride), round(height / stride)
    if swift:
        cols, rows = max(1, cols), max(1, rows)
    area = cols * rows * stride**2
    if area > maximum:
        scale = math.sqrt(width * height / maximum)
        cols, rows = (math.floor(side / scale / stride) for side in (width, height))
        if swift and min(cols, rows) == 0:
            raise Problem("invalid_resize")
        cols, rows = max(1, cols), max(1, rows)
    elif area < minimum:
        scale = math.sqrt(minimum / (width * height))
        cols, rows = (math.ceil(side * scale / stride) for side in (width, height))
    return cols, rows


class LocalChat:
    """Use local tokenizer assets. No Hub calls, model weights or custom model code."""

    def __init__(self, folder, family):
        try:
            import transformers
            from transformers import Qwen2TokenizerFast
        except ImportError as exc:
            raise ValueError("Install the chat extra to use --tokenizer") from exc

        if not folder.is_dir():
            raise ValueError("--tokenizer must point to a local tokenizer directory")
        self.info = {"transformers": transformers.__version__, "files": {}}
        for filename in (
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.json",
            "chat_template.jinja",
            "config.json",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
        ):
            path = folder / filename
            if path.is_file():
                self.info["files"][filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        if "tokenizer.json" not in self.info["files"]:
            raise ValueError("Missing tokenizer.json")
        spec = folder / "config.json"
        if spec.is_file():
            model_type = json.loads(spec.read_text(encoding="utf-8")).get("model_type")
            expected = {"qwen2.5-vl": "qwen2_5_vl", "qwen3-vl": "qwen3_vl"}[family]
            if model_type and model_type not in (expected, expected + "_moe"):
                raise ValueError("Tokenizer directory and --model disagree")
        cfg = folder / "preprocessor_config.json"
        if cfg.is_file():
            config = json.loads(cfg.read_text(encoding="utf-8"))
            patch = config.get("patch_size", STRIDES[family] // 2)
            if patch * config.get("merge_size", 2) != STRIDES[family]:
                raise ValueError("Image processor stride and --model disagree")
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(folder), local_files_only=True)
        plain = folder / "chat_template.jinja"
        legacy = folder / "chat_template.json"
        if plain.is_file():
            template = plain.read_text(encoding="utf-8")
        elif legacy.is_file():
            template = json.loads(legacy.read_text(encoding="utf-8")).get("chat_template")
        else:
            template = self.tokenizer.chat_template
        if not isinstance(template, str) or not template.strip():
            raise ValueError("A local Qwen chat template is required")
        self.template = template
        self.info["template_sha256"] = hashlib.sha256(template.encode()).hexdigest()
        self.ids = [self.tokenizer.convert_tokens_to_ids(t) for t in MARKERS]
        if None in self.ids or len(set(self.ids)) != 3:
            raise ValueError("Tokenizer lacks distinct Qwen image markers")
        for token, token_id in zip(MARKERS, self.ids):
            if self.tokenizer.encode(token * 2, add_special_tokens=False) != [token_id] * 2:
                raise ValueError("Tokenizer does not preserve repeated Qwen image markers")

    def layout(self, messages, count):
        ids = self.tokenizer.apply_chat_template(
            messages, chat_template=self.template, tokenize=True, add_generation_prompt=False
        )
        starts = [i for i, value in enumerate(ids) if value == self.ids[1]]
        if (
            len(starts) != count
            or any(ids[i - 1 : i + 2] != self.ids for i in starts)
            or any(ids.count(v) != count for v in self.ids)
        ):
            raise Problem("template_marker_mismatch")
        return len(ids), starts


def estimate(sizes, stride, minimum, maximum, layout, *, swift=False):
    """Each unexpanded image marker is replaced by its merged patch count."""
    images = []
    extra = 0
    for index, (width, height) in enumerate(sizes, 1):
        try:
            cols, rows = grid(width, height, stride, minimum, maximum, swift=swift)
        except Problem as exc:
            raise Problem(exc.code, index) from None
        count = cols * rows
        detail = {
            "index": index,
            "width": width,
            "height": height,
            "resized_width": cols * stride,
            "resized_height": rows * stride,
            "tokens": count,
        }
        if layout is not None:
            start = layout[1][index - 1] + extra
            detail["pad_start"] = start
            detail["pad_end"] = start + count
        images.append(detail)
        extra += count - 1
    visual = sum(img["tokens"] for img in images)
    return {
        "images": images,
        "image_tokens": visual,
        "minimum_length": visual + 2 * len(images),
        "sequence_length": layout[0] + extra if layout is not None else None,
    }


def classify(estimate, limit):
    """Intervals are zero-based half-open. A limit of n keeps positions [0,n)."""
    length = estimate["sequence_length"]
    if length is None:
        status = "over_minimum" if estimate["minimum_length"] > limit else "unresolved"
        return status, None
    if length <= limit:
        return "fits", None
    for image in estimate["images"]:
        if limit <= image["pad_start"]:
            return "lost_image", image["index"]
        if limit < image["pad_end"]:
            return "split_image", image["index"]
        if limit == image["pad_end"]:
            return "missing_vision_end", image["index"]
    return "tail_cut", None
