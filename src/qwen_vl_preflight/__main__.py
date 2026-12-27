"""Command line interface."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .budget import STRIDES, LocalChat
from .profiles import MODELS
from .recipes import load_recipe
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
    parser = argparse.ArgumentParser(description="Check local VLM image chats before training.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true", help="Run five local fixtures")
    inputs.add_argument("--data", type=Path, help="JSONL or JSON array of image chats")
    inputs.add_argument(
        "--llamafactory", type=Path, metavar="CONFIG", help="LLaMA-Factory SFT YAML or JSON"
    )
    inputs.add_argument("--ms-swift", type=Path, metavar="CONFIG", help="ms-swift SFT YAML or JSON")
    parser.add_argument(
        "--dataset", help="One configured dataset name (LLaMA-Factory) or file (ms-swift)"
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        help="Training working directory for paths inside a config (default: current directory)",
    )
    parser.add_argument("--root", type=Path, help="Override the local image root")
    parser.add_argument("--out", type=Path, required=True, help="New directory for diagnostics")
    parser.add_argument(
        "--model", choices=MODELS, help="Default: generic quality checks, or qwen3-vl for --demo"
    )
    parser.add_argument(
        "--no-html", action="store_true", help="Skip the interactive report for large scans"
    )
    parser.add_argument("--min-pixels", type=int, help="Minimum area (Qwen3: 65536, Qwen2.5: 3136)")
    parser.add_argument("--max-pixels", type=int, nargs="+", help="One or more per-image area caps")
    parser.add_argument("--limit", type=int, nargs="+", help="One or more sequence limits")
    parser.add_argument(
        "--tokenizer", type=Path, help="Trusted local Qwen tokenizer and chat template"
    )
    parser.add_argument(
        "--check-labels",
        action="store_true",
        help="Estimate supervised labels and image retention for a supported unpacked Qwen SFT config",
    )
    parser.add_argument(
        "--decode", action="store_true", help="Load pixel data to catch decoding errors"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 on invalid rows or any overflow"
    )
    args = parser.parse_args(argv)
    if args.check_labels and (not args.tokenizer or not (args.llamafactory or args.ms_swift)):
        parser.error("--check-labels requires --tokenizer and --llamafactory or --ms-swift")
    recipe = None
    if args.llamafactory or args.ms_swift:
        try:
            recipe = load_recipe(args)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.error(str(exc))
        args.data, args.root, args.model = recipe.source, recipe.root, recipe.model
        if args.model != "generic" and not args.limit and recipe.limit:
            args.limit = [recipe.limit]
        if args.model in STRIDES:
            if args.ms_swift and args.min_pixels is not None:
                parser.error("For ms-swift set image_min_token_num in model_kwargs")
            args.max_pixels = args.max_pixels or [recipe.maximum]
            if args.min_pixels is None:
                args.min_pixels = recipe.minimum
    elif args.dataset is not None or args.workdir:
        parser.error("--dataset and --workdir require a training config")
    if args.demo and args.root:
        parser.error("--root cannot be used with --demo")
    model = args.model or ("qwen3-vl" if args.demo else "generic")
    if args.data and model != "generic" and not args.limit:
        parser.error(
            "Supply --limit to check sequence budgets, or --model generic for quality only"
        )
    if args.limit and min(args.limit) <= 0:
        parser.error("Require positive limits")
    limits = args.limit or [1536]
    if model in STRIDES:
        if args.data and not args.max_pixels:
            parser.error("Supply --max-pixels for Qwen models")
        minimum = args.min_pixels
        if minimum is None and not recipe:
            minimum = 65536 if model == "qwen3-vl" else 3136
        maxima = args.max_pixels or [1048576, 262144]
        if (minimum is not None and minimum <= 0) or any(
            k is not None and k < (minimum or 1) for k in maxima
        ):
            parser.error("Require 0 < min-pixels <= max-pixels")
    else:
        if args.max_pixels or args.min_pixels is not None or args.tokenizer:
            parser.error("Pixel caps and --tokenizer require a Qwen model")
        minimum, maxima = None, [None]
        if model == "generic":
            if args.limit:
                parser.error("Choose a model to use --limit")
            limits = [None]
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
            "html": not args.no_html,
            "recipe": recipe,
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
    print(f"Saved to {args.out / ('report.md' if args.no_html else 'report.html')}")
    overflow = any(
        case["counts"].get(status, 0)
        for case in data["scenarios"]
        for status in (*CUTS, "over_minimum", "truncated", "dropped")
    )
    return int(args.strict and (data["invalid"] > 0 or overflow))


if __name__ == "__main__":
    raise SystemExit(main())
