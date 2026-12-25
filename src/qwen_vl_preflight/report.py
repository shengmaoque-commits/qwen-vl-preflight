"""Stream audit files into a new directory without changing the training data."""

import csv
import json
import os
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import PIL

from .budget import STRIDES, classify, estimate
from .records import Problem, image_sizes, normalize, read_rows

CUTS = ("split_image", "lost_image", "missing_vision_end", "tail_cut")
COLUMNS = (
    "row",
    "issue",
    "image_index",
    "max_pixels",
    "limit",
    "status",
    "image_tokens",
    "minimum_length",
    "sequence_length",
)


def _version():
    try:
        return version("qwen-vl-preflight")
    except PackageNotFoundError:
        return "source"


def _render(data):
    cfg = data["settings"]
    complete = cfg["mode"] == "chat"
    lines = [
        "# Qwen-VL preflight",
        "",
        f"{data['records']} records / {data['valid']} evaluated / {data['invalid']} invalid",
        "",
        (
            f"Model family: {cfg['model']}. Image minimum: {cfg['min_pixels']} pixels. "
            f"Input checks: {cfg['image_check']}."
        ),
        "",
    ]
    if complete:
        lines += [
            "Local chat template, no generation prompt, one example per sequence, right truncation.",
            "",
            "| Max pixels | Limit | Fits | Split image | Lost image | Missing end | Tail cut | Recovered |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        columns = ("fits", *CUTS, "recovered")
    else:
        lines += [
            (
                "Image-only lower bound, including two vision markers per image. "
                "Unresolved rows still require a tokenizer check."
            ),
            "",
            "| Max pixels | Limit | Definitely over | Unresolved |",
            "| ---: | ---: | ---: | ---: |",
        ]
        columns = ("over_minimum", "unresolved")
    for scenario in data["scenarios"]:
        counts = scenario["counts"]
        cells = [scenario["max_pixels"], scenario["limit"], *(counts[k] for k in columns)]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    if complete:
        lines += [
            "",
            (
                f"Recovered counts examples that exceeded the sequence limit at the first "
                f"cap ({cfg['max_pixels'][0]} pixels per image) and now fit at the same limit. "
                "They are included in Fits."
            ),
            (
                "Tail cut means the image blocks survive but later tokens are lost. "
                "The first affected image determines the category."
            ),
        ]
    if data["invalid"]:
        lines += ["", "## Invalid rows", ""]
        for code, count in sorted(data["problems"].items()):
            lines.append(f"- {code} ({count})")
    lines += [
        "",
        f"Row numbers use {cfg['numbering']}. Image indexes start at 1.",
        (
            "Inspect [rows.csv](rows.csv) for row numbers and [images.jsonl](images.jsonl) "
            "for resized dimensions and any zero-based, half-open image token spans."
        ),
        "These checks do not model packing, trainer-specific masking, or GPU memory.",
    ]
    return "\n".join(lines) + "\n"


def _scan(source, root, folder, settings, chat):
    totals = Counter()
    problems = Counter()
    maxima = settings["max_pixels"]
    limits = settings["limits"]
    stride = STRIDES[settings["model"]]
    keys = ("fits", *CUTS, "recovered") if chat else ("over_minimum", "unresolved")
    stats = {(cap, limit): dict.fromkeys(keys, 0) for cap in maxima for limit in limits}
    with (
        (folder / "rows.csv").open("w", encoding="utf-8", newline="") as output,
        (folder / "images.jsonl").open("w", encoding="utf-8") as details,
    ):
        writer = csv.DictWriter(output, fieldnames=COLUMNS)
        writer.writeheader()
        for row_number, row in read_rows(source):
            totals["records"] += 1
            try:
                messages, paths = normalize(row)
                sizes = image_sizes(paths, root, settings["image_check"] == "decode")
                layout = chat.layout(messages, len(sizes)) if chat else None
                budgets = [
                    estimate(sizes, stride, settings["min_pixels"], cap, layout) for cap in maxima
                ]
            except Problem as exc:
                writer.writerow(
                    {
                        "row": row_number,
                        "status": "invalid",
                        "issue": exc.code,
                        "image_index": exc.image,
                    }
                )
                problems[exc.code] += 1
                continue
            totals["valid"] += 1
            for cap, budget in zip(maxima, budgets):
                details.write(json.dumps({"row": row_number, "max_pixels": cap, **budget}) + "\n")
                for limit in limits:
                    status, image = classify(budget, limit)
                    counts = stats[cap, limit]
                    counts[status] += 1
                    if status == "fits" and budgets[0]["sequence_length"] > limit:
                        counts["recovered"] += 1
                    writer.writerow(
                        {
                            "row": row_number,
                            "max_pixels": cap,
                            "limit": limit,
                            "status": status,
                            "image_index": image,
                            "image_tokens": budget["image_tokens"],
                            "minimum_length": budget["minimum_length"],
                            "sequence_length": budget["sequence_length"],
                        }
                    )
    if not totals["records"]:
        raise ValueError("No records in input")
    return {
        "schema": 1,
        "settings": settings,
        "records": totals["records"],
        "valid": totals["valid"],
        "invalid": sum(problems.values()),
        "problems": dict(problems),
        "scenarios": [
            {"max_pixels": cap, "limit": limit, "counts": counts}
            for (cap, limit), counts in stats.items()
        ],
    }


def audit(
    source, root, out, *, model, minimum, maxima, limits, chat=None, decode=False, demo=False
):
    """Stream JSONL. JSON arrays additionally require memory for the input list."""
    if os.path.lexists(out):
        raise FileExistsError(f"Choose a new output directory: {out}")
    if not root.is_dir():
        raise ValueError("The image root must be an existing directory")
    settings = {
        "version": _version(),
        "pillow": PIL.__version__,
        "mode": "chat" if chat else "lower_bound",
        "tokenizer": chat.info if chat else None,
        "demo": demo,
        "model": model,
        "min_pixels": minimum,
        "max_pixels": maxima,
        "limits": limits,
        "stride": STRIDES[model],
        "add_generation_prompt": False,
        "truncation": "right",
        "image_check": "decode" if decode else "header",
        "numbering": "1-based array indexes"
        if source.suffix.lower() == ".json"
        else "1-based physical JSONL lines",
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "report"
        folder.mkdir()
        data = _scan(source, root.resolve(), folder, settings, chat)
        message = _render(data)
        (folder / "summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        (folder / "report.md").write_text(message, encoding="utf-8")
        if os.path.lexists(out):
            raise FileExistsError(f"Output already exists: {out}")
        folder.rename(out)
    return data, message
