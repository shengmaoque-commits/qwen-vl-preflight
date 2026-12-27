"""Build the three downloadable supervision reports from synthetic recipe fixtures."""

import json
import runpy
import shutil
import sys
from pathlib import Path

from qwen_vl_preflight.__main__ import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "recipes"


def build(tokenizer, out):
    out.mkdir(parents=True, exist_ok=False)
    config = out / "recipes"
    shutil.copytree(EXAMPLES, config, ignore=shutil.ignore_patterns("images", "__pycache__"))
    runpy.run_path(str(config / "make_images.py"))["make_images"](config)
    swift = json.loads((config / "swift.json").read_text(encoding="utf-8"))
    swift["truncation_strategy"] = "right"
    (config / "swift-right.json").write_text(json.dumps(swift, indent=2) + "\n", encoding="utf-8")
    for name, filename in [
        ("llamafactory", "factory.yaml"),
        ("ms-swift", "swift.json"),
        ("ms-swift-right", "swift-right.json"),
    ]:
        result = main(
            [
                "--llamafactory" if name == "llamafactory" else "--ms-swift",
                str(config / filename),
                "--workdir",
                str(config),
                "--tokenizer",
                str(tokenizer),
                "--check-labels",
                "--limit",
                "1024",
                "1150",
                "1163",
                "2048",
                "--max-pixels",
                "589824",
                "262144",
                "--out",
                str(out / name),
            ]
        )
        if result:
            raise ValueError("Unexpected scanner failure")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
