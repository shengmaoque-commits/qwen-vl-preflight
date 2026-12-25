import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from PIL import Image

from qwen_vl_preflight.__main__ import demo_files, main
from qwen_vl_preflight.report import audit


class Layout:
    def __init__(self):
        self.info = {"fixture": True}

    def layout(self, messages, count):
        return (24, [7, 12]) if count == 2 else (18, [5])


class CliTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "output"
        self.source = self.root / "train.jsonl"
        self.flags = ["--model", "qwen3-vl", "--limit", "1536", "--max-pixels", "1048576"]
        self.good = {
            "id": "sample-secret",
            "messages": [{"role": "user", "content": "<image> private-content"}],
            "images": ["private-name.png"],
        }
        Image.new("L", (88, 95)).save(self.root / "private-name.png")

    def cli(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main([*args, "--out", str(self.out)])

    def test_demo_includes_deliberate_errors(self):
        self.assertEqual(self.cli("--demo"), 0)
        data = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(data["records"], 5)
        self.assertEqual(data["valid"], 3)
        self.assertEqual(data["problems"], {"missing_image": 1, "placeholder_mismatch": 1})
        self.assertEqual(data["scenarios"][0]["counts"], {"over_minimum": 1, "unresolved": 2})

    def test_jsonl_line_numbers_strict_and_privacy(self):
        self.source.write_text("\n{broken\n\n" + json.dumps(self.good), encoding="utf-8")
        self.assertEqual(self.cli("--data", str(self.source), *self.flags, "--strict"), 1)
        with (self.out / "rows.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            [(r["row"], r["status"]) for r in rows], [("2", "invalid"), ("4", "unresolved")]
        )
        self.assertEqual(rows[0]["issue"], "invalid_json")
        for path in self.out.iterdir():
            text = path.read_text(encoding="utf-8")
            for secret in ["private-name", "sample-secret", "private-content", str(self.root)]:
                self.assertNotIn(secret, text)

    def test_paired_recovery_is_per_limit(self):
        source = demo_files(self.root)
        data, _ = audit(
            source,
            self.root,
            self.out,
            model="qwen3-vl",
            minimum=65536,
            maxima=[1048576, 262144],
            limits=[1536, 4096],
            chat=Layout(),
        )
        counts = [r["counts"] for r in data["scenarios"]]
        self.assertEqual([r["recovered"] for r in counts], [0, 0, 1, 0])
        self.assertEqual(counts[0]["split_image"], 1)
        self.assertEqual(counts[2]["fits"], 3)
        with (self.out / "images.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(s) for s in f]
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["images"][1]["pad_start"], 1035)

    def test_json_array_and_strict_overflow(self):
        path = self.root / "train.json"
        path.write_text(json.dumps([self.good]), encoding="utf-8")
        self.assertEqual(self.cli("--data", str(path), *self.flags, "--limit", "10", "--strict"), 1)
        self.assertIn("array indexes", (self.out / "summary.json").read_text(encoding="utf-8"))

    def test_no_clobber_or_partial_reports(self):
        self.source.write_text("", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.cli("--data", str(self.source), *self.flags)
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        marker = self.out / "keep"
        marker.write_bytes(b"keep")
        with self.assertRaises(SystemExit):
            self.cli("--demo")
        self.assertEqual(marker.read_bytes(), b"keep")

    def test_invalid_options(self):
        for args in [
            [],
            ["--data", str(self.source)],
            ["--demo", "--limit", "1", "1"],
            ["--demo", "--max-pixels", "100"],
            ["--demo", "--root", "x"],
        ]:
            with self.assertRaises(SystemExit):
                self.cli(*args)
            self.assertFalse(self.out.exists())
