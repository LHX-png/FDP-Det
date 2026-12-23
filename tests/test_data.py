"""Small input checks that run without the FLIR images or model assets."""

import json
import tempfile
import unittest
from pathlib import Path

from fdpdet import CLASSES, ROOT
from fdpdet.assets import read_text_bank
from prepare_data import box_to_yolo, read_split


class DataTests(unittest.TestCase):
    def test_split_membership(self):
        train = set(read_split("train"))
        val = set(read_split("val"))
        self.assertEqual((len(train), len(val)), (5339, 1135))
        self.assertTrue(train.isdisjoint(val))

    def test_box_clipping(self):
        self.assertEqual(box_to_yolo([-5, 0, 15, 10], 20, 10), (0.25, 0.5, 0.5, 1.0))
        self.assertIsNone(box_to_yolo([15, 8, 0.5, 2], 20, 10))
        self.assertIsNone(box_to_yolo([30, 5, 4, 2], 20, 10))

    def test_prompt_order(self):
        prompts = json.loads((ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
        self.assertEqual(tuple(prompts), CLASSES)
        for group in prompts.values():
            self.assertEqual(len(set(group)), 3)
            self.assertTrue(all(isinstance(p, str) and p.strip() for p in group))

    def test_bank_rejects_swapped_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vectors.json"
            names = list(CLASSES)
            names[0], names[1] = names[1], names[0]
            path.write_text(json.dumps({"names": names}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "class order"):
                read_text_bank(path)
