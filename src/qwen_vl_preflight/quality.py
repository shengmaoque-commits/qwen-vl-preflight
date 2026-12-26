"""Per-row indicators for image-chat supervised fine-tuning."""

import hashlib
import json
from collections import Counter

COLUMNS = ("row", "issue", "turns", "images", "flags", "duplicate_of")


class Quality:
    def __init__(self):
        self.first = {}
        self.flags = Counter()
        self.warned = self.images = self.multi_image = 0

    def check(self, row, messages, paths, *, extra_flags=()):
        flags = list(extra_flags)
        roles = [turn["role"] for turn in messages if turn["role"] != "system"]
        if roles[-1] != "assistant":
            flags.append("missing_reply")
        if roles[0] != "user" or any(a == b for a, b in zip(roles, roles[1:])):
            flags.append("role_order")
        if any(
            turn["role"] == "assistant"
            and not any(part.get("text", "").strip() for part in turn["content"])
            for turn in messages
        ):
            flags.append("blank_reply")
        if len(set(paths)) < len(paths):
            flags.append("repeated_image")
        # Normalize field aliases, ignore IDs, keep exact text and ordered path strings.
        # The digest is only an in-memory index and is never exported.
        key = hashlib.sha256(json.dumps([messages, paths], separators=(",", ":")).encode()).digest()
        first = self.first.setdefault(key, row)
        if first != row:
            flags.append("duplicate")
        self.images += len(paths)
        self.multi_image += int(len(paths) > 1)
        self.warned += int(bool(flags))
        self.flags.update(flags)
        return {
            "row": row,
            "turns": len(messages),
            "images": len(paths),
            "flags": "|".join(flags),
            "duplicate_of": first if first != row else None,
        }

    def summary(self):
        return {
            "image_references": self.images,
            "multi_image_rows": self.multi_image,
            "flagged_rows": self.warned,
            "flags": dict(self.flags),
        }
