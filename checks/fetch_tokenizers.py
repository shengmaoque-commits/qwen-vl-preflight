"""Optional reproducibility helper. Only fetch public tokenizer and configuration files."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISIONS = {
    "Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203",
    "Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
}
FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "chat_template.json",
)


def fetch(root, name):
    folder = root / name
    root.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(folder):
        raise FileExistsError(f"Choose a fresh folder for {name}")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        for key in FILES:
            url = f"https://huggingface.co/Qwen/{name}/resolve/{REVISIONS[name]}/{key}"
            print(f"Fetching {name}/{key}", flush=True)
            with urlopen(url, timeout=60) as response:
                blob = response.read(16 * 1024 * 1024)
            if not isinstance(json.loads(blob), dict):
                raise TypeError(f"Expected JSON for {name}/{key}")
            (stage / key).write_bytes(blob)
        stage.rename(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--only", choices=REVISIONS)
    args = parser.parse_args()
    for model in [args.only] if args.only else REVISIONS:
        fetch(args.folder, model)
