"""Forecast assistant supervision for a narrow set of unpacked Qwen SFT templates."""

from typing import NamedTuple

from .budget import MARKERS
from .records import Problem

VERSIONS = {"llamafactory": "0.9.5", "ms-swift": "4.6.2"}
TEMPLATES = {
    "llamafactory": {"qwen3-vl": "qwen3_vl_nothink", "qwen2.5-vl": "qwen2_vl"},
    "ms-swift": {"qwen3-vl": "qwen3_vl", "qwen2.5-vl": "qwen2_5_vl"},
}
FLAGS = ("no_labels", "partial_labels", "incomplete_image", "still_over")
FIELDS = ("labels", "kept_labels", "kept_length", "kept_image_tokens", "training_flags")


def check_profile(cfg, recipe):
    """Fail closed when the configured prompt or loss policy is outside our reference."""
    factory = recipe.framework == "llamafactory"
    expected = TEMPLATES[recipe.framework].get(recipe.model)
    if not expected or (cfg.get("template") or (None if factory else expected)) != expected:
        raise ValueError("--check-labels requires a supported Qwen Instruct template")
    if recipe.packing or cfg.get("neat_packing"):
        raise ValueError("--check-labels requires unpacked SFT")
    if recipe.system == "" or any(
        cfg.get(k)
        for k in ("train_on_prompt", "mask_history", "response_prefix", "enable_thinking")
    ):
        raise ValueError("--check-labels requires default assistant-only supervision")
    if not factory and (
        cfg.get("template_backend", "swift") != "swift"
        or cfg.get("loss_scale", "default") != "default"
        or cfg.get("use_chat_template") is False
        or cfg.get("chat_template")
        or cfg.get("external_plugins")
    ):
        raise ValueError("--check-labels requires the default Swift template backend and loss")
    return expected


class Turn(NamedTuple):
    prompt: int  # includes vision delimiters, excludes image pads
    reply: int  # includes im_end and the trailing newline
    images: int


def encode_turns(messages, chat, model):
    """Tokenize prompt and reply separately, preserving the trainer's loss boundary."""
    system = "You are a helpful assistant." if model == "qwen2.5-vl" else ""
    dialog = []
    for message in messages:
        content = "".join(
            "".join(MARKERS) if b["type"] == "image" else b["text"] for b in message["content"]
        )
        if any(tag in content for tag in ("<think>", "</think>", "<img>", "<tool_call>")):
            raise Problem("unsupported_template_tag")
        if message["role"] == "system":
            system = content
        else:
            if message["role"] != ("user", "assistant")[len(dialog) % 2]:
                raise Problem("invalid_sft_dialog")
            dialog.append(content)
    if not dialog or len(dialog) % 2:
        raise Problem("invalid_sft_dialog")

    def encode(text):
        return chat.tokenizer.encode(text, add_special_tokens=False)

    prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    turns, starts = [], []
    offset = 0
    for i in range(0, len(dialog), 2):
        prompt = f"{prefix}<|im_start|>user\n{dialog[i]}<|im_end|>\n<|im_start|>assistant\n"
        source = encode(prompt)
        target = encode(dialog[i + 1] + "<|im_end|>\n")
        pads = [j for j, token in enumerate(source) if token == chat.ids[1]]
        if len(pads) != prompt.count(MARKERS[1]) or any(
            source[j - 1 : j + 2] != chat.ids for j in pads
        ):
            raise Problem("template_marker_mismatch")
        starts.extend(offset + j for j in pads)
        turns.append(Turn(len(source) - len(pads), len(target), len(pads)))
        offset += len(source) + len(target)
        prefix = ""
    return (offset, starts), turns


def _image(tokens, start, end):
    return {"kept": tokens, "start": start, "end": end}


def _factory(turns, images, limit):
    # Earlier turns are kept whole. Only the final included turn shares its remaining
    # budget between a prefix of the prompt and a separate prefix of the response.
    length = labels = index = 0
    for prompt, reply, count in turns:
        room = limit - length
        if not room:
            break
        prompt += sum(im["tokens"] for im in images[index : index + count])
        index += count
        if 2 * reply < room:
            keep = reply
        elif 2 * prompt < room:
            keep = min(reply, room - prompt)
        else:
            keep = min(reply, int(room * (reply / (prompt + reply))))
        boundary = length + min(prompt, room - keep)
        labels += keep
        length = boundary + keep
    retained = [
        _image(
            max(0, min(im["tokens"], boundary - im["pad_start"])),
            boundary >= im["pad_start"],
            boundary > im["pad_end"],
        )
        for im in images
    ]
    return length, labels, retained


def _swift(turns, budget, limit, left):
    # Image pads are protected. Project both reply intervals and delimiters onto
    # the axis of non-pad tokens, then intersect them with the surviving window.
    visual = budget["image_tokens"]
    other = budget["sequence_length"] - visual
    room = max(0, min(limit - visual, other))
    lo = other - room if left else 0
    hi = lo + room
    retained = []
    removed = 0
    for im in budget["images"]:
        end = im["pad_start"] - removed
        retained.append(_image(im["tokens"], lo <= end - 1 < hi, lo <= end < hi))
        removed += im["tokens"]
    first_pad = budget["images"][0]["pad_start"]
    labels = position = 0
    for prompt, reply, _ in turns:
        start = position + prompt
        position = start + reply
        labels += max(0, min(position, hi) - max(start, lo))
        # The first retained position cannot be a causal target.
        if room and start <= lo < position and lo < first_pad:
            labels -= 1
    return visual + room, labels, retained


def project(turns, budget, limit, strategy):
    """One scenario. A dropped example has no post-cut sequence or label count."""
    overflow = budget["sequence_length"] > limit
    if overflow and strategy == "delete":
        return {
            "status": "dropped",
            "kept_labels": None,
            "kept_length": None,
            "kept_image_tokens": None,
            "flags": [],
            "images": [],
        }
    if strategy == "turn_budget":
        length, labels, images = _factory(turns, budget["images"], limit)
    else:
        length, labels, images = _swift(turns, budget, limit, strategy == "left")
    flags = []
    if not labels:
        flags.append("no_labels")
    elif labels < budget["labels"]:
        flags.append("partial_labels")
    if any(
        not (after["start"] and after["end"]) or after["kept"] != before["tokens"]
        for after, before in zip(images, budget["images"])
    ):
        flags.append("incomplete_image")
    if length > limit:
        flags.append("still_over")
    return {
        "status": "truncated" if overflow else "fits",
        "kept_labels": labels,
        "kept_length": length,
        "kept_image_tokens": sum(im["kept"] for im in images),
        "flags": flags,
        "images": images,
    }
