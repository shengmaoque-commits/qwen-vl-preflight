"""Exercise packaged recipe inputs and recorded trainer results without trainer installs."""

import copy
import csv
import io
import json
import runpy
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from qwen_vl_preflight.__main__ import main
from qwen_vl_preflight.recipes import Recipe
from qwen_vl_preflight.records import Problem
from qwen_vl_preflight.training_rows import training_row

PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT / "examples" / "recipes"


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "fixture"
        shutil.copytree(FIXTURES, self.root, ignore=shutil.ignore_patterns("__pycache__", "images"))
        runpy.run_path(str(self.root / "make_images.py"))["make_images"](self.root)
        self.factory = self.root / "factory.yaml"
        self.swift = self.root / "swift.json"

    def scan(self, *options, code=0, directory="out"):
        self.out = self.root / directory
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            try:
                got = main(
                    [*map(str, options), "--workdir", str(self.root), "--out", str(self.out)]
                )
            except SystemExit as exc:
                got = exc.code
        self.assertEqual(got, code, err.getvalue())
        if code == 2:
            self.assertFalse(self.out.exists())
            return err.getvalue()
        return json.loads((self.out / "summary.json").read_text(encoding="utf-8"))

    def csv(self, name):
        with (self.out / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def rewrite(self, **updates):
        cfg = json.loads(self.swift.read_text(encoding="utf-8"))
        cfg.update(updates)
        self.swift.write_text(json.dumps(cfg), encoding="utf-8")

    def test_offline_trainer_reference(self):
        ref = json.loads(
            (PROJECT / "checks" / "training-reference.json").read_text(encoding="utf-8")
        )
        self.assertEqual(ref["matched"], {"conversations": 26, "image_occurrences": 42})
        self.factory.write_text(
            self.factory.read_text(encoding="utf-8").replace(
                "dataset: comparisons", "dataset: comparisons,instructions"
            ),
            encoding="utf-8",
        )
        records = images = 0
        for model in ("qwen3-vl", "qwen2.5-vl"):
            for name in ("comparisons", "instructions", "swift"):
                with self.subTest(name=name, model=model):
                    flags = (
                        ["--ms-swift", self.swift]
                        if name == "swift"
                        else ["--llamafactory", self.factory, "--dataset", name]
                    )
                    data = self.scan(*flags, "--model", model, directory=name + model)
                    expected = [
                        c for c in ref["cases"] if c["dataset"] == name and c["model"] == model
                    ]
                    self.assertEqual(data["valid"], len(expected))
                    budgets = [
                        json.loads(line)
                        for line in (self.out / "images.jsonl")
                        .read_text(encoding="utf-8")
                        .splitlines()
                    ]
                    self.assertEqual(len(budgets), len(expected))
                    checks = self.csv("quality.csv")
                    for result, case in zip(budgets, expected):
                        records += 1
                        images += len(result["images"])
                        self.assertEqual(result["row"], case["row"])
                        self.assertEqual(int(checks[case["row"] - 1]["turns"]), case["turns"])
                        self.assertEqual(result["image_tokens"], case["visual_tokens"])
                        self.assertEqual(
                            [
                                [i["resized_width"], i["resized_height"], i["tokens"]]
                                for i in result["images"]
                            ],
                            case["images"],
                        )
        self.assertEqual((records, images), (26, 42))

    def test_factory_config_and_mapping(self):
        data = self.scan("--llamafactory", self.factory, "--strict", code=1)
        self.assertEqual(data["settings"]["model"], "qwen3-vl")
        self.assertEqual(data["settings"]["max_pixels"], [589824])
        self.assertEqual(data["settings"]["limits"], [1024])
        self.assertEqual(data["settings"]["recipe"]["training_strategy"], "turn_budget")
        self.assertEqual(data["problems"], {"missing_image": 1, "placeholder_mismatch": 1})
        self.assertEqual(data["scenarios"][0]["counts"], {"over_minimum": 1, "unresolved": 4})
        self.assertEqual(self.csv("quality.csv")[3]["duplicate_of"], "3")
        self.assertTrue(
            all(
                r["training_strategy"] == "turn_budget" and r["framework"] == "llamafactory"
                for r in self.csv("rows.csv")
            )
        )
        self.assertIn("llamafactory", (self.out / "report.md").read_text(encoding="utf-8"))

    def test_swift_implicit_tags_and_scope(self):
        self.rewrite(
            packing=True,
            truncation_strategy="left",
            columns=json.dumps({"question_text": "query", "reply": "response", "photos": "images"}),
        )
        result = self.scan(
            "--ms-swift", self.swift, "--limit", "1024", "1500", "--max-pixels", "262144", "589824"
        )
        self.assertEqual(result["quality"]["flags"], {"swift_added_tags": 3, "duplicate": 1})
        self.assertEqual(result["problems"], {"missing_image": 1})
        self.assertEqual(len(result["scenarios"]), 4)
        cfg = result["settings"]["recipe"]
        self.assertTrue(cfg["packing"])
        self.assertEqual(cfg["training_strategy"], "left")
        self.assertEqual(cfg["configured_limit"], 1024)
        self.assertEqual(cfg["processor_max_pixels"], 1048576)
        self.assertEqual(self.csv("quality.csv")[6]["flags"], "swift_added_tags")
        self.assertEqual(len(self.csv("rows.csv")), 25)

    def test_swift_optional_cap_and_token_precedence(self):
        self.rewrite(
            max_pixels=None, model_kwargs='{"MAX_PIXELS": 49152, "IMAGE_MAX_TOKEN_NUM": "12"}'
        )
        result = self.scan("--ms-swift", self.swift)
        self.assertEqual(result["settings"]["max_pixels"], [None])
        self.assertEqual(result["settings"]["recipe"]["processor_max_pixels"], 12288)
        self.assertEqual(result["scenarios"][0]["counts"]["over_minimum"], 0)
        self.assertEqual(result["valid"], 6)

    def test_quality_without_model_or_limit(self):
        self.rewrite(model="custom", max_length=None)
        data = self.scan("--ms-swift", self.swift)
        self.assertEqual(data["settings"]["mode"], "quality")
        self.assertEqual(data["scenarios"][0]["counts"], {"checked": 6})

    def test_missing_limit_is_not_guessed(self):
        self.rewrite(max_length=None)
        self.assertIn("--limit", self.scan("--ms-swift", self.swift, code=2))
        self.assertEqual(
            self.scan("--ms-swift", self.swift, "--limit", "8192")["settings"]["limits"], [8192]
        )

    def test_explicit_dataset_and_default_directory(self):
        self.factory.write_text(
            "dataset: comparisons,instructions\nmedia_dir: images\n", encoding="utf-8"
        )
        self.assertIn("Multiple datasets", self.scan("--llamafactory", self.factory, code=2))
        result = self.scan(
            "--llamafactory", self.factory, "--dataset", "instructions", "--model", "qwen2.5-vl"
        )
        self.assertEqual(result["valid"], 2)
        self.assertEqual(result["settings"]["limits"], [2048])
        self.assertEqual(result["settings"]["recipe"]["format"], "alpaca")

    def test_swift_selection_and_privacy(self):
        self.rewrite(
            dataset=["another/file.json", "data/swift.jsonl"],
            api_key="BAD_SECRET",
            system="Hidden system prompt",
            report_to="an-account",
        )
        self.scan("--ms-swift", self.swift, code=2)
        self.scan("--ms-swift", self.swift, "--dataset", "not-configured.jsonl", code=2)
        self.scan("--ms-swift", self.swift, "--dataset", "data/swift.jsonl")
        for path in self.out.iterdir():
            text = path.read_text(encoding="utf-8")
            for secret in [
                "Hidden system prompt",
                "BAD_SECRET",
                "an-account",
                "question_text",
                "a.png",
                "Both are solid colors",
                str(self.root),
            ]:
                self.assertNotIn(secret, text)

    def test_bad_configs_never_execute_or_output(self):
        self.factory.write_text("!!python/object/apply:print [DO_NOT_ECHO]", encoding="utf-8")
        self.assertNotIn("DO_NOT_ECHO", self.scan("--llamafactory", self.factory, code=2))
        for bad in [
            {"dataset": "https://example.org/train.jsonl"},
            {"dataset": "remote/name#50"},
            {"max_length": False},
            {"max_pixels": -1},
            {"columns": {"a": "query", "b": "query"}},
            {"model_kwargs": {"image_min_token_num": 10, "image_max_token_num": 5}},
            {"model_kwargs": "{broken"},
            {"truncation_strategy": "split"},
        ]:
            with self.subTest(bad=bad):
                shutil.copyfile(FIXTURES / "swift.json", self.swift)
                self.rewrite(**bad)
                self.scan("--ms-swift", self.swift, code=2)

    def test_remote_factory_and_preference_configs_rejected(self):
        registry = self.root / "data" / "dataset_info.json"
        item = json.loads(registry.read_text())["comparisons"]
        for changes in [
            {"script_url": "loader.py"},
            {"hf_hub_url": "remote"},
            {"ranking": True},
            {"columns": {}},
            {"tags": {"role_tag": "from"}},
        ]:
            registry.write_text(
                json.dumps({"comparisons": dict(item, **changes)}), encoding="utf-8"
            )
            self.scan("--llamafactory", self.factory, code=2)

    def test_image_root_and_absolute_paths(self):
        outside = self.root / "outside.png"
        shutil.copyfile(self.root / "images" / "a.png", outside)
        self.rewrite(columns={})
        rows = [
            {"query": "<image>", "response": "ok", "images": [s]}
            for s in (
                str(self.root / "images" / "a.png"),
                str(outside),
                "https://example.org/x.jpg",
                "../outside.png",
            )
        ]
        (self.root / "data" / "swift.jsonl").write_text(
            "\n".join(map(json.dumps, rows)), encoding="utf-8"
        )
        data = self.scan("--ms-swift", self.swift, "--root", self.root / "images")
        self.assertEqual(data["valid"], 1)
        self.assertEqual(data["problems"], {"nonlocal_path": 1, "outside_root": 2})

    def test_factory_strict_turns_and_system(self):
        cfg = Recipe(
            "llamafactory",
            self.factory,
            self.root,
            "sharegpt",
            {"images": "pics", "messages": "dialog", "system": "intro"},
            {
                "role_tag": "r",
                "content_tag": "t",
                "user_tag": "u",
                "assistant_tag": "a",
                "system_tag": "s",
            },
        )
        row = {
            "dialog": [
                {"r": "s", "t": "first"},
                {"r": "u", "t": "<image>"},
                {"r": "a", "t": "yes"},
            ],
            "intro": "fallback",
            "pics": ["a.png"],
        }
        messages, paths, _ = training_row(row, cfg)
        self.assertEqual(messages[0]["content"][0]["text"], "first")
        self.assertEqual(paths, ["a.png"])
        with self.assertRaisesRegex(Problem, "invalid_sft_dialog"):
            training_row(dict(row, dialog=row["dialog"][:-1]), cfg)
        with self.assertRaisesRegex(Problem, "missing_column"):
            training_row({"dialog": row["dialog"]}, cfg)

    def test_swift_rows_and_role_aliases(self):
        cfg = Recipe("ms-swift", self.swift, self.root, "auto", {})
        for row in [
            {
                "messages": [
                    {"role": "user", "content": "<image>Describe."},
                    {"role": "assistant", "content": "Blue."},
                ],
                "images": [{"path": "a.png", "bytes": None}],
            },
            {
                "conversations": [
                    {"from": "human", "value": "<image>Describe."},
                    {"from": "bot", "value": "Blue."},
                ],
                "image": "a.png",
            },
            {"conversation": [{"human": "<image>Describe.", "gpt": "Blue."}], "images": ["a.png"]},
            {"instruction": "<image>Describe.", "input": "", "output": "Blue.", "images": "a.png"},
            {"question": "<image>Describe.", "answer": "Blue.", "images": ["a.png"]},
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "a.png"}},
                            {"type": "text", "text": "Describe."},
                        ],
                    },
                    {"role": "assistant", "content": "Blue."},
                ]
            },
        ]:
            original = copy.deepcopy(row)
            messages, paths, flags = training_row(row, cfg)
            self.assertEqual(paths, ["a.png"])
            self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
            self.assertEqual(
                messages[0]["content"], [{"type": "image"}, {"type": "text", "text": "Describe."}]
            )
            self.assertEqual(flags, [])
            self.assertEqual(row, original)

    def test_system_fallback_and_dataset_priority(self):
        cfg = Recipe("ms-swift", self.swift, self.root, "auto", {}, system="config")
        row = {"images": ["img.png"], "query": "Describe", "response": "Blue"}
        for data, expected in [(row, "config"), (dict(row, system="dataset"), "dataset")]:
            messages, _, flags = training_row(data, cfg)
            self.assertEqual(
                messages[0], {"role": "system", "content": [{"type": "text", "text": expected}]}
            )
            self.assertEqual(messages[1]["content"][0], {"type": "image"})
            self.assertEqual(flags, ["swift_added_tags"])

    def test_swift_max_model_fallback(self):
        self.rewrite(max_length=None, max_model_len=2048)
        data = self.scan("--ms-swift", self.swift)
        self.assertEqual(data["settings"]["limits"], [2048])

    def test_malformed_rows_recover(self):
        bad = [
            {"query": "x", "history": ["oops"], "response": "ok"},
            {"query": "<image>", "images": {"bytes": "binary", "path": None}},
            {"messages": [{"role": "user", "content": "<image>"}, {"role": [], "content": "ok"}]},
            {"query": "x", "response": "ok", "rejected_response": "no"},
        ]
        self.rewrite(columns={})
        (self.root / "data" / "swift.jsonl").write_text(
            "bad\n" + "\n".join(map(json.dumps, bad)), encoding="utf-8"
        )
        result = self.scan("--ms-swift", self.swift, "--strict", code=1)
        self.assertEqual(result["invalid"], 5)
        self.assertEqual(
            [r["issue"] for r in self.csv("rows.csv")],
            [
                "invalid_json",
                "invalid_history",
                "unsupported_media",
                "invalid_role",
                "unsupported_preference",
            ],
        )
