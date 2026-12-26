"""Read image chat datasets without disclosing training text in diagnostics."""

import json
import re
import warnings
from pathlib import Path, PureWindowsPath

from PIL import Image


class Problem(ValueError):
    """Stable, non-sensitive failure code and an optional one-based image position."""

    def __init__(self, code, image=None):
        self.code, self.image = code, image
        super().__init__(code)


def read_rows(source):
    """Report physical lines for JSONL, one-based positions for a JSON array."""
    with source.open("r", encoding="utf-8-sig") as f:
        if source.suffix.lower() == ".json":
            rows = json.load(f)
            if not isinstance(rows, list):
                raise ValueError("Expected an array in the .json file")
            yield from enumerate(rows, 1)
        else:
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        yield n, json.loads(line)
                    except json.JSONDecodeError:
                        yield n, Problem("invalid_json")


def _text(text):
    if not isinstance(text, str):
        raise Problem("invalid_text")
    if "<video>" in text or "<audio>" in text:
        raise Problem("unsupported_media")
    if any(
        tag in text
        for tag in (
            "<|image_pad|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|video_pad|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|placeholder|>",
        )
    ):
        raise Problem("reserved_token")
    return {"type": "text", "text": text}


def normalize(row):
    """Produce HF-style turns and image paths in placeholder order."""
    if isinstance(row, Problem):
        raise row
    if not isinstance(row, dict):
        raise Problem("invalid_record")
    if any(row.get(k) for k in ("video", "videos", "audio", "audios")):
        raise Problem("unsupported_media")
    if row.get("tools") or row.get("functions"):
        raise Problem("unsupported_tools")
    if "messages" in row and "conversations" in row:
        raise Problem("ambiguous_messages")
    turns = row.get("messages", row.get("conversations"))
    if not isinstance(turns, list) or not turns:
        raise Problem("missing_messages")
    if "image" in row and "images" in row:
        raise Problem("ambiguous_images")
    external = row.get("images", row.get("image", []))
    if isinstance(external, str):
        external = [external]
    if not isinstance(external, list):
        raise Problem("invalid_image_list")
    # A separate system field can change template length. Never silently drop it.
    if row.get("system"):
        turns = [{"role": "system", "content": row["system"]}, *turns]
    messages, slots = [], []
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict) or turn.get("tool_calls"):
            raise Problem("unsupported_turn")
        role = turn.get("role", turn.get("from"))
        if not isinstance(role, str):
            raise Problem("invalid_role")
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        if role not in ("system", "user", "assistant") or (role == "system" and i):
            raise Problem("invalid_role")
        content = turn.get("content", turn.get("value"))
        blocks = []
        if isinstance(content, str):
            for part in re.split("(<image>)", content):
                if part == "<image>":
                    slots.append(None)
                    blocks.append({"type": "image"})
                elif part:
                    blocks.append(_text(part))
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    raise Problem("invalid_block")
                kind = block.get("type")
                if kind == "text":
                    if isinstance(block.get("text"), str) and "<image>" in block["text"]:
                        raise Problem("mixed_placeholder_formats")
                    blocks.append(_text(block.get("text")))
                elif kind in ("image", "image_url"):
                    path = block.get(kind)
                    if isinstance(path, dict):
                        path = path.get("url")
                    slots.append(path)
                    blocks.append({"type": "image"})
                else:
                    raise Problem("unsupported_media")
        else:
            raise Problem("invalid_content")
        if not blocks:
            raise Problem("empty_turn")
        if role != "user" and any(b["type"] == "image" for b in blocks):
            raise Problem("non_user_image")
        messages.append({"role": role, "content": blocks})
    if any(x is not None for x in slots):
        if external or any(x is None for x in slots):
            raise Problem("mixed_image_sources")
        paths = slots
    else:
        if len(external) != len(slots):
            raise Problem("placeholder_mismatch")
        paths = external
    if not paths:
        raise Problem("no_images")
    return messages, paths


def image_sizes(paths, root: Path, decode=False, *, allow_absolute=False):
    """Read local files inside the selected root. Never fetch image URLs."""
    sizes = []
    for i, name in enumerate(paths, 1):
        if not isinstance(name, str) or not name.strip() or "\0" in name:
            raise Problem("invalid_image_path", i)
        local_absolute = allow_absolute and Path(name).is_absolute()
        if name.startswith(("//", "\\\\")) or (
            local_absolute and ":" in name[len(Path(name).drive) :]
        ):
            raise Problem("nonlocal_path", i)
        if not local_absolute and (
            ":" in name or name.startswith(("/", "\\")) or PureWindowsPath(name).drive
        ):
            raise Problem("nonlocal_path", i)
        try:
            file = (root / name).resolve()
            if not file.is_relative_to(root):
                raise Problem("outside_root", i)
            if not file.is_file():
                raise Problem("missing_image", i)
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(file) as im:
                    if getattr(im, "n_frames", 1) != 1:
                        raise Problem("multi_frame_image", i)
                    if im.getexif().get(274, 1) != 1:
                        raise Problem("exif_orientation", i)
                    if decode:
                        im.load()
                    sizes.append(im.size)
        except Problem:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise Problem("image_too_large", i) from None
        except (OSError, RuntimeError, ValueError, SyntaxError, OverflowError):
            raise Problem("unreadable_image", i) from None
    return sizes
