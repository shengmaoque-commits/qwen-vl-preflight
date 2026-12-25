import unittest

from qwen_vl_preflight.budget import classify, estimate, grid
from qwen_vl_preflight.records import Problem


class BudgetTests(unittest.TestCase):
    def test_integer_grids_and_scaling(self):
        self.assertEqual(grid(1024, 1024, 32, 65536, 1048576), (32, 32))
        self.assertEqual(grid(1024, 1024, 32, 65536, 262144), (16, 16))
        self.assertEqual(grid(1024, 1024, 28, 3136, 1048576), (36, 36))
        self.assertEqual(grid(8, 8, 32, 65536, 1048576), (8, 8))
        self.assertEqual(grid(336, 304, 32, 1024, 1048576), (10, 10))

    def test_aspect_ratio_reports_image_number(self):
        with self.assertRaises(Problem) as caught:
            estimate([(400, 300), (802, 4)], 32, 4096, 1048576, None)
        self.assertEqual((caught.exception.code, caught.exception.image), ("aspect_ratio", 2))

    def test_image_only_is_never_a_pass(self):
        data = estimate([(320, 320), (320, 320)], 32, 4096, 1048576, None)
        self.assertEqual(data["image_tokens"], 200)
        self.assertEqual(data["minimum_length"], 204)
        self.assertIsNone(data["sequence_length"])
        self.assertEqual(classify(data, 203), ("over_minimum", None))
        self.assertEqual(classify(data, 204), ("unresolved", None))
        self.assertEqual(classify(data, 100000), ("unresolved", None))

    def test_second_image_moves_after_first_expands(self):
        data = estimate([(1024, 1024)] * 2, 32, 65536, 1048576, (24, [7, 12]))
        first, second = data["images"]
        self.assertEqual((first["pad_start"], first["pad_end"]), (7, 1031))
        self.assertEqual((second["pad_start"], second["pad_end"]), (1035, 2059))
        self.assertEqual(data["sequence_length"], 2070)
        self.assertEqual(classify(data, 1536), ("split_image", 2))
        smaller = estimate([(1024, 1024)] * 2, 32, 65536, 262144, (24, [7, 12]))
        self.assertEqual(smaller["sequence_length"], 534)
        self.assertEqual(classify(smaller, 1536), ("fits", None))

    def test_every_boundary(self):
        data = estimate([(64, 64), (64, 64)], 32, 4096, 10000, (18, [3, 10]))
        cases = {
            3: ("lost_image", 1),
            4: ("split_image", 1),
            7: ("missing_vision_end", 1),
            8: ("lost_image", 2),
            13: ("lost_image", 2),
            14: ("split_image", 2),
            17: ("missing_vision_end", 2),
            18: ("tail_cut", None),
            23: ("tail_cut", None),
            24: ("fits", None),
        }
        for limit, want in cases.items():
            with self.subTest(limit=limit):
                self.assertEqual(classify(data, limit), want)
