"""Build a reproducible interactive demo using only generated images."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from qwen_vl_preflight.budget import LocalChat
from qwen_vl_preflight.report import audit


def make_rows(root):
    for i, size in enumerate([(1024, 1024), (1024, 1024), (336, 448), (800, 512), (480, 720)]):
        Image.new("RGB", size, color=(40 * i, 100, 60)).save(root / f"{i}.png")
    source = root / "synthetic.jsonl"
    with source.open("w", encoding="utf-8") as file:
        for i in range(1, 121):
            paths = [f"{i % 5}.png"]
            if i % 8 == 1:
                paths = ["0.png", "1.png"]
            elif i % 10 == 0:
                paths = ["3.png", "4.png", "0.png"]
            elif i % 19 == 0:
                paths = ["2.png", "2.png"]
            prompt = "<image>" * len(paths) + f" Describe sample {i}."
            if i % 13 == 0:
                paths[0] = "absent.png"
            elif i % 23 == 0:
                prompt += "<image>"
            turns = [{"role": "user", "content": prompt}]
            if i % 17:
                answer = "A solid color." if i % 11 else " Color" * 1500
                turns.append({"role": "assistant", "content": answer})
            row = json.dumps({"images": paths, "messages": turns})
            if i == 2:
                duplicate = row
            file.write((duplicate if i % 14 == 0 else row) + "\n")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, message = audit(
            make_rows(root),
            root,
            args.out,
            model="qwen3-vl",
            minimum=65536,
            maxima=[1048576, 524288, 262144],
            limits=[1536, 1024, 4096],
            chat=LocalChat(args.tokenizer, "qwen3-vl"),
            demo=True,
        )
        print(message)
