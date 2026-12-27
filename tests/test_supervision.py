"""Boundary tests with tiny, hand-counted sequences. No tokenizer download required."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from qwen_vl_preflight.__main__ import main
from qwen_vl_preflight.budget import MARKERS
from qwen_vl_preflight.records import Problem, normalize
from qwen_vl_preflight.supervision import Turn, check_profile, encode_turns, project


class CharTokenizer:
    """One ID per character except for markers, which get their own distinct IDs."""

    def __init__(self):
        self.ids = [1, 2, 3]
        self.info = {"transformers": "test"}

    @property
    def tokenizer(self):
        return self

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        for marker, token in zip(MARKERS, self.ids):
            text = text.replace(marker, chr(token))
        return list(map(ord, text))


class RetentionTests(unittest.TestCase):
    def setUp(self):
        # 3 ordinary tokens, start, 4 pads, end, 2 ordinary tokens, 3 labels.
        self.turns = [Turn(7, 3, 1)]
        self.budget = {
            "sequence_length": 14,
            "image_tokens": 4,
            "labels": 3,
            "images": [{"tokens": 4, "pad_start": 4, "pad_end": 8}],
        }

    def cut(self, limit, strategy):
        return project(self.turns, self.budget, limit, strategy)

    def test_drop_is_distinct_from_retained_without_supervision(self):
        dropped = self.cut(13, "delete")
        self.assertEqual(dropped["status"], "dropped")
        self.assertIsNone(dropped["kept_labels"])
        self.assertIsNone(dropped["kept_length"])
        self.assertEqual(dropped["flags"], [])
        for strategy in ("left", "right"):
            result = self.cut(3, strategy)
            self.assertEqual(result["kept_length"], 4)
            self.assertEqual(result["kept_labels"], 0)
            self.assertEqual(result["flags"], ["no_labels", "incomplete_image", "still_over"])
            self.assertNotIn("still_over", self.cut(4, strategy)["flags"])

    def test_factory_keeps_targets_while_losing_a_marker(self):
        for limit, kept, end in [(7, 0, False), (10, 3, False), (11, 4, False), (12, 4, True)]:
            result = self.cut(limit, "turn_budget")
            self.assertEqual(result["kept_labels"], 3)
            self.assertEqual(result["images"], [{"kept": kept, "start": True, "end": end}])
            self.assertEqual("incomplete_image" in result["flags"], not end)

    def test_factory_partial_allocation_and_multiple_turns(self):
        self.assertEqual(self.cut(6, "turn_budget")["kept_labels"], 1)
        turns = [*self.turns, Turn(4, 7, 0)]
        budget = {**self.budget, "sequence_length": 25, "labels": 10}
        result = project(turns, budget, 23, "turn_budget")
        self.assertEqual(result["kept_labels"], 8)
        self.assertEqual(result["kept_length"], 23)
        self.assertEqual(result["flags"], ["partial_labels"])
        self.assertEqual(project(turns, budget, 14, "turn_budget")["kept_labels"], 3)

    def test_swift_windows_have_different_labels_and_markers(self):
        left, right = self.cut(10, "left"), self.cut(10, "right")
        self.assertEqual(left["kept_labels"], 3)
        self.assertEqual(left["images"], [{"kept": 4, "start": False, "end": True}])
        self.assertEqual(right["flags"], ["no_labels"])
        self.assertEqual(right["images"], [{"kept": 4, "start": True, "end": True}])
        self.assertEqual(self.cut(13, "right")["kept_labels"], 2)
        self.assertEqual(self.cut(13, "right")["flags"], ["partial_labels"])

    def test_left_window_masks_position_zero_before_first_image(self):
        turns = [Turn(3, 8, 0), Turn(4, 2, 1)]
        budget = {
            "sequence_length": 21,
            "labels": 10,
            "image_tokens": 4,
            "images": [{"tokens": 4, "pad_start": 12, "pad_end": 16}],
        }
        # Drop 5 text tokens, including two labels. Mask the first surviving target.
        self.assertEqual(project(turns, budget, 16, "left")["kept_labels"], 7)

    def test_equal_limit_keeps_everything(self):
        for strategy in ("turn_budget", "delete", "left", "right"):
            result = self.cut(14, strategy)
            self.assertEqual(result["status"], "fits")
            self.assertEqual(result["kept_labels"], 3)
            self.assertEqual(result["kept_length"], 14)
            self.assertEqual(result["flags"], [])

    def test_system_and_loss_boundaries(self):
        messages, _ = normalize(
            {
                "images": ["a.png"],
                "messages": [
                    {"role": "user", "content": "<image>"},
                    {"role": "assistant", "content": "\nOK."},
                ],
            }
        )
        layout, turns = encode_turns(messages, CharTokenizer(), "qwen3-vl")
        self.assertEqual(turns[0].reply, len("\nOK.<|im_end|>\n"))
        self.assertEqual(layout[1], [len("<|im_start|>user\n") + 1])
        old, _ = encode_turns(messages, CharTokenizer(), "qwen2.5-vl")
        self.assertGreater(old[0], layout[0])
        with self.assertRaisesRegex(Problem, "invalid_sft_dialog"):
            encode_turns(messages[:-1], CharTokenizer(), "qwen3-vl")
        messages[1]["content"][0]["text"] = "<think>private</think>"
        with self.assertRaisesRegex(Problem, "unsupported_template_tag"):
            encode_turns(messages, CharTokenizer(), "qwen3-vl")

    def test_checks_require_default_unpacked_profiles(self):
        recipe = SimpleNamespace(framework="ms-swift", model="qwen3-vl", packing=False, system=None)
        self.assertEqual(check_profile({}, recipe), "qwen3_vl")
        for bad in (
            {"loss_scale": "last_round"},
            {"template_backend": "jinja"},
            {"use_chat_template": False},
            {"response_prefix": "private"},
            {"template": "qwen2_5_vl"},
            {"enable_thinking": True},
        ):
            with self.assertRaisesRegex(ValueError, "check-labels"):
                check_profile(bad, recipe)
        recipe.packing = True
        with self.assertRaisesRegex(ValueError, "unpacked"):
            check_profile({}, recipe)
        recipe.packing, recipe.framework = False, "llamafactory"
        cfg = {"template": "qwen3_vl_nothink"}
        for bad in ({"mask_history": True}, {"train_on_prompt": True}, {"template": "qwen3_vl"}):
            with self.assertRaisesRegex(ValueError, "check-labels"):
                check_profile({**cfg, **bad}, recipe)

    def test_cli_requires_config_and_tokenizer(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            for options in (["--demo", "--tokenizer", tmp], ["--ms-swift", "example.json"]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    main([*options, "--out", str(out), "--check-labels"])
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(out.exists())

    def test_private_data_and_summary_across_caps(self):
        from PIL import Image

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "model": "Qwen/Qwen3-VL-2B-Instruct",
                "dataset": ["rows.jsonl"],
                "truncation_strategy": "right",
                "system": "private-system",
                "max_length": 64,
            }
            spec = root / "args.json"
            spec.write_text(json.dumps(config), encoding="utf-8")
            image = "private-file.png"
            Image.new("RGB", (512, 512)).save(root / image)
            row = {"query": "<image>private-query", "response": "private-reply", "images": [image]}
            (root / "rows.jsonl").write_text("\n" + json.dumps(row) + "\n", encoding="utf-8")
            out = root / "report"
            with (
                patch("qwen_vl_preflight.__main__.LocalChat", return_value=CharTokenizer()),
                redirect_stdout(io.StringIO()),
            ):
                code = main(
                    [
                        "--ms-swift",
                        str(spec),
                        "--workdir",
                        tmp,
                        "--tokenizer",
                        tmp,
                        "--out",
                        str(out),
                        "--strict",
                        "--check-labels",
                        "--max-pixels",
                        "262144",
                        "65536",
                        "--limit",
                        "64",
                        "1024",
                    ]
                )
            self.assertEqual(code, 1)
            for path in out.iterdir():
                self.assertNotIn("private-", path.read_text(encoding="utf-8"))
            data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(data["settings"]["mode"], "supervision")
            self.assertEqual(len(data["scenarios"]), 4)
            for case in data["scenarios"]:
                self.assertEqual(case["training_flags"]["no_labels"], int(case["limit"] == 64))
                self.assertEqual(
                    case["training_flags"]["still_over"],
                    int(case["limit"] == 64 and case["max_pixels"] == 262144),
                )
            self.assertEqual(data["scenarios"][0]["supervision"]["kept_labels"], 0)
            self.assertTrue((out / "rows.csv").read_text().splitlines()[1].startswith("2,"))
