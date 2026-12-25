"""Command line interface."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .budget import STRIDES, LocalChat
from .report import CUTS, audit


def demo_files(folder):
    """Create disposable solid-color fixtures. No network or model weights."""
    for name, size in (("a.png", (1024, 1024)), ("b.png", (1024, 1024)), ("small.png", (320, 448))):
        Image.new("RGB", size).save(folder / name)
    rows = [
        (["a.png", "b.png"], "Compare these <image> and <image>."),
        (["small.png"], "<image> Describe."),
        (["a.png"], "<image> Compare with <image>."),
        (["absent.png"], "Describe <image>."),
        (["a.png"], "Describe <image>."),
    ]
    dataset = folder / "sample.jsonl"
    with dataset.open("w", encoding="utf-8") as f:
        for images, text in rows:
            f.write(
                json.dumps(
                    {
                        "images": images,
                        "messages": [
                            {"role": "user", "content": text},
                            {"role": "assistant", "content": "Done."},
                        ],
                    }
                )
                + "\n"
            )
    return dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check Qwen-VL image examples before training.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true", help="Run five local fixtures")
    inputs.add_argument("--data", type=Path, help="JSONL or JSON array of image chats")
    parser.add_argument("--root", type=Path, help="Image root (default: dataset directory)")
    parser.add_argument("--out", type=Path, required=True, help="New directory for diagnostics")
    parser.add_argument("--model", choices=STRIDES, help="Model family (required for real data)")
    parser.add_argument("--min-pixels", type=int, help="Minimum area (Qwen3: 65536, Qwen2.5: 3136)")
    parser.add_argument("--max-pixels", type=int, nargs="+", help="One or more per-image area caps")
    parser.add_argument("--limit", type=int, nargs="+", help="One or more sequence limits")
    parser.add_argument(
        "--tokenizer", type=Path, help="Trusted local Qwen tokenizer and chat template"
    )
    parser.add_argument(
        "--decode", action="store_true", help="Load pixel data to catch decoding errors"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 on invalid rows or any overflow"
    )
    args = parser.parse_args(argv)
    if args.demo and args.root:
        parser.error("--root only applies to --data")
    if args.data and not (args.model and args.max_pixels and args.limit):
        parser.error("With --data, specify --model, --max-pixels and --limit")
    model = args.model or "qwen3-vl"
    minimum = args.min_pixels
    if minimum is None:
        minimum = 65536 if model == "qwen3-vl" else 3136
    maxima = args.max_pixels or [1048576, 262144]
    limits = args.limit or [1536]
    if minimum <= 0 or any(k < minimum for k in maxima) or min(limits) <= 0:
        parser.error("Require positive limits and 0 < min-pixels <= max-pixels")
    if len(set(maxima)) != len(maxima) or len(set(limits)) != len(limits):
        parser.error("Choose distinct limits and pixel caps")
    if args.data and args.data.suffix.lower() not in (".json", ".jsonl"):
        parser.error("--data requires a .json or .jsonl file")
    try:
        chat = LocalChat(args.tokenizer, model) if args.tokenizer else None
        config = {
            "model": model,
            "minimum": minimum,
            "maxima": maxima,
            "limits": limits,
            "chat": chat,
            "decode": args.decode,
            "demo": args.demo,
        }
        if args.demo:
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                data, message = audit(demo_files(root), root, args.out, **config)
        else:
            data, message = audit(args.data, args.root or args.data.parent, args.out, **config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(message)
    print(f"Saved to {args.out / 'report.md'}")
    overflow = any(
        case["counts"].get(status, 0)
        for case in data["scenarios"]
        for status in (*CUTS, "over_minimum")
    )
    return int(args.strict and (data["invalid"] > 0 or overflow))


if __name__ == "__main__":
    raise SystemExit(main())
