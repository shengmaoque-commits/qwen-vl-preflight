"""Run the installed scanner on the same rows as the pinned CPU trainer reference."""

import csv
import json
import runpy
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import yaml

from qwen_vl_preflight.__main__ import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "recipes"
MODELS = {"qwen3-vl": "Qwen3-VL-2B-Instruct", "qwen2.5-vl": "Qwen2.5-VL-3B-Instruct"}
STRATEGIES = ("turn_budget", "delete", "left", "right")


def samples():
    # Two-image overflow, history, Chinese and a long answer before the first image.
    pairs = (EXAMPLES / "data/pairs.jsonl").read_text(encoding="utf-8").splitlines()
    for line in (1, 2, 5):
        row = json.loads(pairs[line - 1])
        yield [m["body"] for m in row["dialog"]], row["photos"]
    yield ["List colors.", "blue " * 40, "\nWhat color is <image>?", "\nBlue."], ["tiny.png"]


def prepare(root):
    shutil.copytree(EXAMPLES, root, ignore=shutil.ignore_patterns("images", "__pycache__"))
    runpy.run_path(str(root / "make_images.py"))["make_images"](root)
    factory, swift = [], []
    for texts, paths in samples():
        dialog = [
            {"speaker": ("person", "model")[i % 2], "body": text} for i, text in enumerate(texts)
        ]
        factory.append({"dialog": dialog, "photos": paths})
        swift.append(
            {
                "question_text": texts[-2],
                "reply": texts[-1],
                "history": list(zip(texts[:-2:2], texts[1:-2:2])),
                "photos": ["images/" + name for name in paths],
            }
        )
    for filename, rows in (("pairs", factory), ("swift", swift)):
        (root / "data" / (filename + ".jsonl")).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )


def verify(root, tokenizers, ref, model, strategy):
    lf = strategy == "turn_budget"
    config = root / ("factory.yaml" if lf else "swift.json")
    args = yaml.safe_load(config.read_text(encoding="utf-8"))
    if lf:
        args["template"] = "qwen3_vl_nothink" if model == "qwen3-vl" else "qwen2_vl"
        args["model_name_or_path"] = MODELS[model]
    else:
        args.update(model=MODELS[model], truncation_strategy=strategy)
    spec = root / "config.json"
    spec.write_text(json.dumps(args), encoding="utf-8")
    out = root / f"{model}-{strategy}"
    with redirect_stdout(StringIO()):
        code = main(
            [
                "--llamafactory" if lf else "--ms-swift",
                str(spec),
                "--workdir",
                str(root),
                "--tokenizer",
                str(tokenizers / MODELS[model]),
                "--check-labels",
                "--strict",
                "--limit",
                *map(str, ref["limits"]),
                "--out",
                str(out),
            ]
        )
    assert code == 1
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    lines = (out / "images.jsonl").read_text(encoding="utf-8").splitlines()
    with (out / "rows.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = ref["cases"][model][strategy]
    assert len(lines) == summary["valid"] == len(expected) and not summary["invalid"]
    assert len(rows) == len(lines) * len(ref["limits"])
    for i, line in enumerate(lines):
        budget = json.loads(line)
        before = [
            budget["sequence_length"],
            budget["labels"],
            [im["tokens"] for im in budget["images"]],
        ]
        assert before == expected[i]["before"], (model, strategy, i, before, expected[i])
        for j, limit in enumerate(ref["limits"]):
            item = budget["retention"][j]
            after = [
                item["kept_length"],
                item["kept_labels"],
                [im["kept"] for im in item["images"]],
                sum(im["start"] for im in item["images"]),
                sum(im["end"] for im in item["images"]),
            ]
            target = expected[i]["after"][j]
            assert after == target, (model, strategy, i, limit, after, target)
            row = rows[i * len(ref["limits"]) + j]
            assert row["kept_labels"] == (str(target[1]) if target[1] is not None else "")
            assert row["training_flags"] == "|".join(item["flags"])
            assert row["status"] == (
                "dropped" if target[0] is None else "truncated" if before[0] > limit else "fits"
            )
    for scenario in summary["scenarios"]:
        group = [row for row in rows if int(row["limit"]) == scenario["limit"]]
        assert scenario["supervision"] == {
            "longest": max(int(row["sequence_length"]) for row in group),
            "labels": sum(int(row["labels"]) for row in group),
            "kept_labels": sum(int(row["kept_labels"] or 0) for row in group),
        }
        for key, n in scenario["training_flags"].items():
            assert n == sum(key in row["training_flags"].split("|") for row in group)
        for key, n in scenario["counts"].items():
            assert n == sum(key == row["status"] for row in group)
    return len(rows)


def compare(tokenizers, reference):
    ref = json.loads(reference.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "recipes"
        prepare(root)
        matched = sum(
            verify(root, tokenizers, ref, model, strategy)
            for model in MODELS
            for strategy in STRATEGIES
        )
        assert matched == ref["summary"]["scenarios"]
        print(f"Matched {matched} trainer scenarios")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(__file__).with_name("label-reference.json"))
