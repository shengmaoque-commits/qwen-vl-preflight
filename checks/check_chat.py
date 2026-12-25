"""Exercise the installed CLI with real, local Qwen tokenizers and no model weights."""

import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def compare(root):
    checks = json.loads(Path(__file__).with_name("reference.json").read_text(encoding="utf-8"))
    for family, data in checks.items():
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "report"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "qwen_vl_preflight",
                    "--demo",
                    "--model",
                    family,
                    "--tokenizer",
                    str(root / data["model"]),
                    "--out",
                    str(out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            rows = [json.loads(line) for line in (out / "images.jsonl").read_text().splitlines()]
            demo = [row for row in rows if row["row"] == 1]
            expected = [case for case in data["cases"] if case["case"] == "demo"]
            assert len(demo) == len(expected) == 2
            for row, ref in zip(demo, expected):
                assert row["max_pixels"] == ref["max_pixels"]
                assert row["sequence_length"] == ref["reference_length"], row
                assert [[im["pad_start"], im["pad_end"]] for im in row["images"]] == ref[
                    "reference_spans"
                ]
            with (out / "rows.csv").open(encoding="utf-8", newline="") as f:
                statuses = [
                    (r["status"], r["image_index"]) for r in csv.DictReader(f) if r["row"] == "1"
                ]
            assert statuses == [("split_image", "2"), ("fits", "")], statuses
            print(family, [row["sequence_length"] for row in demo], statuses)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
