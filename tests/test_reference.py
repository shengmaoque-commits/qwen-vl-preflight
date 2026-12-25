"""Network-free regression test with lengths recorded from real Transformers processing."""

import json
import unittest
from pathlib import Path

from qwen_vl_preflight.budget import STRIDES, estimate


class ReferenceTests(unittest.TestCase):
    def test_image_tokens_for_both_families(self):
        cases = {
            "demo": [(1024, 1024)] * 2,
            "odd": [(801, 411)],
            "tiny": [(19, 21)],
            "wide": [(2051, 71)],
            "rounded": [(336, 304)],
            "mixed": [(400, 800), (620, 250), (64, 71)],
            "adjacent": [(773, 831), (1024, 768)],
        }
        data = json.loads(
            (Path(__file__).resolve().parents[1] / "checks" / "reference.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(set(data), set(STRIDES))
        for family, group in data.items():
            self.assertEqual(len(group["cases"]), 14)
            for row in group["cases"]:
                sizes = cases[row["case"]]
                with self.subTest(family=family, case=row["case"], cap=row["max_pixels"]):
                    got = estimate(
                        sizes, STRIDES[family], row["min_pixels"], row["max_pixels"], None
                    )
                    expected = [end - start for start, end in row["reference_spans"]]
                    self.assertEqual([i["tokens"] for i in got["images"]], expected)
                    self.assertLessEqual(got["minimum_length"], row["reference_length"])
