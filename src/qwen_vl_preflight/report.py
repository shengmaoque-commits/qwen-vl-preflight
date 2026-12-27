"""Stream audit files into a new directory without changing the training data."""

import csv
import json
import os
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import PIL

from . import quality, supervision
from .budget import STRIDES, classify
from .dashboard import render_html
from .profiles import measure
from .records import Problem, image_sizes, normalize, read_rows
from .training_rows import training_row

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
    training = cfg["mode"] == "supervision"
    lines = [
        "# VLM Preflight",
        "",
        f"{data['records']} records / {data['valid']} evaluated / {data['invalid']} invalid",
        "",
        f"Profile: {cfg['model']}. Input checks: {cfg['image_check']}.",
        "",
    ]
    if "recipe" in cfg:
        recipe = cfg["recipe"]
        lines += [
            (
                f"Training config: {recipe['name']} / {recipe['format']}. "
                f"Training strategy: {recipe['training_strategy']}. Packing: {recipe['packing']}."
            ),
            (
                f"Unpacked SFT estimate using {recipe['label_template']} and "
                f"{recipe['name']} {recipe['reference_version']} rules before batching."
            )
            if training
            else (
                "The audit covers the entire selected file before sampling or packing. "
                "Chat estimates use the local HF template and simulate right truncation. "
                "The trainer can use different templates and token selection rules."
            ),
            "",
        ]
        if recipe["processor_min_pixels"]:
            lines += [
                (
                    "Max pixels below applies before processor resizing. "
                    f"Processor area range: {recipe['processor_min_pixels']} to "
                    f"{recipe['processor_max_pixels']} pixels."
                ),
                "",
            ]
    if cfg["min_pixels"]:
        lines += [f"Minimum area per image: {cfg['min_pixels']} pixels.", ""]
    if training:
        lines += [
            "## Supervision estimate",
            "",
            (
                "Labels count non-ignored causal targets, including supervised reply delimiters. "
                "Dropped rows have no retained sequence. Flags can overlap on retained rows."
            ),
            "",
            "| Max pixels | Limit | Fits | Dropped | Truncated | No labels | Partial labels | Incomplete image | Still over | Labels kept / total | Longest input |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        columns = ("fits", "dropped", "truncated", *supervision.FLAGS)
    elif complete:
        lines += [
            "Local chat template, no generation prompt, one example per sequence, right truncation.",
            "",
            "| Max pixels | Limit | Fits | Split image | Lost image | Missing end | Tail cut | Recovered |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        columns = ("fits", *CUTS, "recovered")
    elif cfg["mode"] == "quality":
        lines += ["Quality only. Sequence length was not checked.", ""]
        columns = ()
    else:
        policy = {
            "llava-1.5": "336 px CLIP crop, 576 visual tokens and no extra markers per image.",
            "internvl3-hf": "448 px tiles, 256 tokens per tile including any thumbnail, plus two markers per image.",
        }.get(cfg["model"], "Merged patches plus two vision markers per image.")
        lines += [
            (
                f"Image-only lower bound. {policy} "
                "Unresolved rows still require the full chat to be measured."
            ),
            "",
            "| Max pixels | Limit | Definitely over | Unresolved |",
            "| ---: | ---: | ---: | ---: |",
        ]
        columns = ("over_minimum", "unresolved")
    for scenario in data["scenarios"] if columns else ():
        counts = {**scenario["counts"], **scenario.get("training_flags", {})}
        cells = [scenario["max_pixels"] or "n/a", scenario["limit"], *(counts[k] for k in columns)]
        if training:
            totals = scenario["supervision"]
            cells.extend(
                [f"{totals['kept_labels']} / {totals['labels']}", totals["longest"] or "n/a"]
            )
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    if complete:
        lines += [
            "",
            (
                f"Recovered counts examples that exceeded the sequence limit at the first "
                f"cap ({cfg['max_pixels'][0] or 'unlimited'} pixels per image) and now fit at the same limit. "
                "They are included in Fits."
            ),
            (
                "Tail cut means the image blocks survive but later tokens are lost. "
                "The first affected image determines the category."
            ),
        ]
    info = data["quality"]
    lines += [
        "",
        "## Quality checks",
        "",
        (
            f"Image references in evaluated rows: {info['image_references']}. "
            f"Multi-image rows: {info['multi_image_rows']}. "
            f"Rows with advisory flags: {info['flagged_rows']}. Flags can overlap."
        ),
        "",
    ]
    for code, count in sorted(info["flags"].items()):
        lines.append(f"- {code} ({count})")
    if data["invalid"]:
        lines += ["", "## Invalid rows", ""]
        for code, count in sorted(data["problems"].items()):
            lines.append(f"- {code} ({count})")
    lines += [
        "",
        f"Row numbers use {cfg['numbering']}. Image indexes start at 1.",
        "See [quality.csv](quality.csv) for flags and the first occurrence of each duplicate.",
        (
            "Inspect [rows.csv](rows.csv) for row numbers and [images.jsonl](images.jsonl) "
            "for resized dimensions and any zero-based, half-open image token spans."
        ),
        "Check nonstandard templates, loss masks and packed batches in the actual trainer."
        if training
        else "These checks do not model packing, trainer-specific masking, or GPU memory.",
    ]
    return "\n".join(lines) + "\n"


def _scan(source, root, folder, settings, chat, recipe):
    totals = Counter()
    problems = Counter()
    maxima = settings["max_pixels"]
    limits = settings["limits"]
    model = settings["model"]
    quality_stats = quality.Quality()
    training = settings["mode"] == "supervision"
    keys = ("fits", *CUTS, "recovered") if chat else ("over_minimum", "unresolved")
    if training:
        keys = ("fits", "dropped", "truncated")
    if model == "generic":
        keys = ("checked",)
    stats = {(cap, limit): dict.fromkeys(keys, 0) for cap in maxima for limit in limits}
    warnings = {k: dict.fromkeys(supervision.FLAGS, 0) for k in stats} if training else {}
    labels = {k: {"labels": 0, "kept_labels": 0, "longest": 0} for k in warnings}
    with (
        (folder / "rows.csv").open("w", encoding="utf-8", newline="") as output,
        (folder / "quality.csv").open("w", encoding="utf-8", newline="") as metadata,
        (folder / "images.jsonl").open("w", encoding="utf-8") as details,
    ):
        context = (
            {"framework": recipe.framework, "training_strategy": recipe.strategy} if recipe else {}
        )
        extra = supervision.FIELDS if training else ()
        writer = csv.DictWriter(output, fieldnames=(*COLUMNS, *context, *extra))
        writer.writeheader()
        checks = csv.DictWriter(metadata, fieldnames=quality.COLUMNS)
        checks.writeheader()
        for row_number, row in read_rows(source):
            totals["records"] += 1
            try:
                flags = []
                if recipe:
                    messages, paths, flags = training_row(row, recipe)
                else:
                    messages, paths = normalize(row)
                sizes = image_sizes(
                    paths, root, settings["image_check"] == "decode", allow_absolute=bool(recipe)
                )
                if training:
                    layout, turns = supervision.encode_turns(messages, chat, model)
                    if len(layout[1]) != len(sizes):
                        raise Problem("template_marker_mismatch")
                else:
                    layout = chat.layout(messages, len(sizes)) if chat else None
                budgets = [
                    measure(sizes, model, settings["min_pixels"], cap, layout, recipe=recipe)
                    for cap in maxima
                ]
            except Problem as exc:
                checks.writerow({"row": row_number, "issue": exc.code})
                writer.writerow(
                    {
                        "row": row_number,
                        "status": "invalid",
                        "issue": exc.code,
                        "image_index": exc.image,
                        **context,
                    }
                )
                problems[exc.code] += 1
                continue
            totals["valid"] += 1
            checks.writerow(quality_stats.check(row_number, messages, paths, extra_flags=flags))
            for cap, budget in zip(maxima, budgets):
                if training:
                    budget["labels"] = sum(turn.reply for turn in turns)
                    budget["retention"] = [
                        supervision.project(turns, budget, limit, recipe.strategy)
                        for limit in limits
                    ]
                details.write(json.dumps({"row": row_number, "max_pixels": cap, **budget}) + "\n")
                for pos, limit in enumerate(limits):
                    fields = {}
                    if training:
                        result = budget["retention"][pos]
                        status, image = result["status"], None
                        summary = labels[cap, limit]
                        summary["labels"] += budget["labels"]
                        summary["kept_labels"] += result["kept_labels"] or 0
                        summary["longest"] = max(summary["longest"], budget["sequence_length"])
                        for flag in result["flags"]:
                            warnings[cap, limit][flag] += 1
                        fields = {
                            "labels": budget["labels"],
                            "kept_labels": result["kept_labels"],
                            "kept_length": result["kept_length"],
                            "kept_image_tokens": result["kept_image_tokens"],
                            "training_flags": "|".join(result["flags"]),
                        }
                    else:
                        status, image = (
                            ("checked", None) if model == "generic" else classify(budget, limit)
                        )
                    counts = stats[cap, limit]
                    counts[status] += 1
                    if not training and status == "fits" and budgets[0]["sequence_length"] > limit:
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
                            **context,
                            **fields,
                        }
                    )
    if not totals["records"]:
        raise ValueError("No records in input")
    return {
        "schema": 3 if training else 2,
        "settings": settings,
        "records": totals["records"],
        "valid": totals["valid"],
        "invalid": sum(problems.values()),
        "problems": dict(problems),
        "quality": quality_stats.summary(),
        "scenarios": [
            {
                "max_pixels": cap,
                "limit": limit,
                "counts": counts,
                **(
                    {"training_flags": warnings[cap, limit], "supervision": labels[cap, limit]}
                    if training
                    else {}
                ),
            }
            for (cap, limit), counts in stats.items()
        ],
    }


def audit(
    source,
    root,
    out,
    *,
    model,
    minimum,
    maxima,
    limits,
    chat=None,
    decode=False,
    demo=False,
    html=True,
    recipe=None,
):
    """Stream JSONL. JSON arrays additionally require memory for the input list."""
    if os.path.lexists(out):
        raise FileExistsError(f"Choose a new output directory: {out}")
    if not root.is_dir():
        raise ValueError("The image root must be an existing directory")
    settings = {
        "version": _version(),
        "pillow": PIL.__version__,
        "mode": "quality" if model == "generic" else ("chat" if chat else "lower_bound"),
        "tokenizer": chat.info if chat else None,
        "demo": demo,
        "model": model,
        "min_pixels": minimum,
        "max_pixels": maxima,
        "limits": limits,
        "stride": STRIDES.get(model),
        "add_generation_prompt": False if chat else None,
        "truncation": "right" if chat else None,
        "image_check": "decode" if decode else "header",
        "numbering": "1-based array indexes"
        if source.suffix.lower() == ".json"
        else "1-based physical JSONL lines",
    }
    if recipe:
        settings["recipe"] = recipe.metadata()
        if recipe.label_template:
            if not chat:
                raise ValueError("--check-labels requires a local tokenizer")
            settings.update(mode="supervision", truncation=recipe.strategy)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "report"
        folder.mkdir()
        data = _scan(source, root.resolve(), folder, settings, chat, recipe)
        message = _render(data)
        (folder / "summary.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        (folder / "report.md").write_text(message, encoding="utf-8")
        if html:
            render_html(folder, data)
        if os.path.lexists(out):
            raise FileExistsError(f"Output already exists: {out}")
        folder.rename(out)
    return data, message
