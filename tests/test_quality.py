import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from PIL import Image

from qwen_vl_preflight.__main__ import main
from qwen_vl_preflight.dashboard import _json
from qwen_vl_preflight.profiles import measure
from qwen_vl_preflight.quality import Quality
from qwen_vl_preflight.records import normalize


class ProfileTests(unittest.TestCase):
    def test_visual_reference(self):
        reference = Path(__file__).resolve().parents[1] / "checks" / "visual-reference.json"
        cases = json.loads(reference.read_text(encoding="utf-8"))["cases"]
        self.assertEqual(len(cases), 20)
        for case in cases:
            with self.subTest(case=case):
                result = measure([case["size"]], case["model"], None, None, None)
                self.assertIsNone(result["sequence_length"])
                for key in ["minimum_length", "image_tokens"]:
                    self.assertEqual(result[key], case[key])

    def test_multi_image_budgets(self):
        sizes = [(336, 336), (800, 800)]
        llava = measure(sizes, "llava-1.5", None, None, None)
        self.assertEqual(llava["minimum_length"], 1152)
        intern = measure(sizes, "internvl3-hf", None, None, None)
        self.assertEqual(intern["minimum_length"], 1540)
        self.assertEqual([im["thumbnail"] for im in intern["images"]], [False, True])

    def test_flags_overlap_and_duplicates_ignore_ids(self):
        checker = Quality()
        sample = {
            "images": ["a", "a"],
            "messages": [
                {"role": "user", "content": "<image>"},
                {"role": "user", "content": "<image>"},
                {"role": "assistant", "content": " "},
            ],
        }
        first = checker.check(2, *normalize(sample))
        self.assertEqual(first["flags"], "role_order|blank_reply|repeated_image")
        second = checker.check(8, *normalize(dict(sample, id="other")))
        self.assertTrue(second["flags"].endswith("duplicate"))
        self.assertEqual(second["duplicate_of"], 2)
        sample["images"] = ["a", "b"]
        self.assertIsNone(checker.check(9, *normalize(sample))["duplicate_of"])
        self.assertEqual(checker.summary()["flagged_rows"], 3)
        self.assertEqual(checker.summary()["flags"]["duplicate"], 1)


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.path = self.root / "train.jsonl"
        Image.new("RGB", (336, 336)).save(self.root / "test-private.png")
        self.row = {
            "image": "test-private.png",
            "conversations": [{"from": "human", "value": "<image> </script>secret-prompt"}],
        }
        self.path.write_text(json.dumps(self.row), encoding="utf-8")

    def scan(self, *flags):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(["--data", str(self.path), "--out", str(self.out), *flags])

    def embedded(self):
        html = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertNotIn("secret-prompt", html)
        self.assertNotIn("test-private", html)
        self.assertIn("default-src 'none'", html)
        raw = html.split('<script type="application/json" id="data">')[1].split("</script>")[0]
        return json.loads(raw)

    def test_generic_flags_not_strict_failures(self):
        self.assertEqual(self.scan("--strict"), 0)
        result = self.embedded()
        self.assertEqual(result["summary"]["quality"]["flags"], {"missing_reply": 1})
        self.assertEqual(result["summary"]["scenarios"][0]["counts"], {"checked": 1})
        budget = result["rows"][0]["budgets"][0]
        self.assertIsNone(budget["image_tokens"])
        self.assertIsNone(budget["minimum_length"])
        self.assertEqual(budget["images"][0]["width"], 336)

    def test_invalid_and_duplicate_physical_lines(self):
        rows = [self.row, {}, dict(self.row, image="gone.png"), self.row]
        self.path.write_text("\n\n".join(map(json.dumps, rows)), encoding="utf-8")
        self.assertEqual(
            self.scan(
                "--model",
                "qwen3-vl",
                "--limit",
                "10",
                "1000",
                "--max-pixels",
                "65536",
                "262144",
                "--strict",
            ),
            1,
        )
        result = self.embedded()
        self.assertEqual([x["row"] for x in result["rows"]], [1, 3, 5, 7])
        self.assertEqual(result["rows"][2]["image_index"], 1)
        self.assertEqual(result["rows"][3]["duplicate_of"], 1)
        for index in (0, 3):
            budgets = result["rows"][index]["budgets"]
            self.assertEqual(len(budgets), 2)
            for item in budgets:
                self.assertEqual(item["outcomes"], [["over_minimum", None], ["unresolved", None]])
        with (self.out / "quality.csv").open(encoding="utf-8", newline="") as file:
            checks = list(csv.DictReader(file))
        self.assertEqual([r["row"] for r in checks], ["1", "3", "5", "7"])
        self.assertEqual(checks[3]["duplicate_of"], "1")
        self.assertEqual(checks[1]["issue"], "missing_messages")
        self.assertEqual(result["summary"], json.loads((self.out / "summary.json").read_text()))

    def test_profile_boundary_and_no_html(self):
        self.assertEqual(self.scan("--model", "llava-1.5", "--limit", "575", "576", "--no-html"), 0)
        self.assertFalse((self.out / "report.html").exists())
        with (self.out / "rows.csv").open(encoding="utf-8", newline="") as file:
            self.assertEqual(
                [r["status"] for r in csv.DictReader(file)], ["over_minimum", "unresolved"]
            )

    def test_all_invalid(self):
        self.path.write_text("bad\n{}", encoding="utf-8")
        self.assertEqual(self.scan("--strict"), 1)
        data = self.embedded()
        self.assertEqual(data["summary"]["valid"], 0)
        self.assertEqual([r["issue"] for r in data["rows"]], ["invalid_json", "missing_messages"])

    def test_mixed_options_rejected(self):
        for flags in [
            ["--limit", "16"],
            ["--model", "generic", "--min-pixels", "0"],
            ["--model", "internvl3-hf", "--limit", "10", "--max-pixels", "1000"],
            ["--model", "llava-1.5", "--limit", "10", "--tokenizer", "missing"],
            ["--model", "qwen2.5-vl", "--limit", "10"],
            ["--model", "llava-1.5"],
        ]:
            with self.assertRaises(SystemExit):
                self.scan(*flags)
            self.assertFalse(self.out.exists())

    def test_script_escape(self):
        value = {"text": "</script><script>&"}
        encoded = _json(value)
        self.assertNotIn("<", encoded)
        self.assertEqual(json.loads(encoded), value)
