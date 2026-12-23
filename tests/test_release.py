"""Regression tests for ablations, split modes, seeds and file integrity."""

import contextlib
import io
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from check_files import checksum, verify, verify_release
from fdpdet import CLASSES, ROOT, VARIANTS, runtime_seed
from fdpdet.cli import load_detector
from fdpdet.model import build_model
from fdpdet.modules import DGT, HFSE, PCD
from prepare_data import read_split
from train import parse_args


class EntryTests(unittest.TestCase):
    def test_user_seeds(self):
        large = 2**80 + 42
        with patch.object(sys, "argv", ["train.py", "--model", "all", "--seed", "0", str(large)]):
            self.assertEqual(parse_args().seed, [0, large])
        with patch.object(sys, "argv", ["train.py"]):
            self.assertEqual(parse_args().seed, [42])
        self.assertEqual(runtime_seed(large), runtime_seed(large))
        self.assertLess(runtime_seed(large), 2**32)
        with patch("ultralytics.YOLO") as loader:
            loader.return_value.names = dict(enumerate(CLASSES))
            loader.return_value.ckpt = {"train_args": {"seed": large}}
            self.assertEqual(load_detector(Path("model.pt"))[1], large)

    def test_invalid_seeds(self):
        for bad in (-1, False, 1.5):
            with self.assertRaises(ValueError):
                build_model("baseline", bad)
        for args in (["-1"], ["42", "42"], ["1.5"]):
            with patch.object(sys, "argv", ["train.py", "--seed", *args]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args()

    def test_combinations(self):
        names = {"hfse": HFSE, "dgt": DGT, "pcd": PCD}
        self.assertEqual({frozenset(x) for x in VARIANTS.values()},
                         {frozenset(c) for n in range(4) for c in itertools.combinations(names, n)})
        text = torch.eye(10, 512)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        for tag, modules in VARIANTS.items():
            with self.subTest(tag=tag):
                net = build_model(tag, 42, text=text if "pcd" in modules else None).eval()
                for name, cls in names.items():
                    self.assertEqual(sum(isinstance(m, cls) for m in net.model), int(name in modules))
                with torch.inference_mode():
                    y = net(torch.zeros(1, 3, 128, 128))[0]
                self.assertEqual(y.shape, (1, 14, 336))
                self.assertTrue(torch.isfinite(y).all())

    def test_protocol(self):
        recipe = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))
        self.assertEqual(recipe, json.loads((ROOT / "Reproduction/protocol.json").read_text(encoding="utf-8")))

    def test_data_modes(self):
        half = set(read_split("train", 50))
        full = set(read_split("train", 100))
        self.assertEqual((len(half), len(full)), (5339, 10678))
        self.assertTrue(half < full)
        self.assertEqual(read_split("val", 50), read_split("val", 100))

    def test_changed_file_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            file = root / "sample"
            file.write_bytes(b"original")
            (root / "manifest").write_text(f"{checksum(file)}  sample\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(verify(root, "manifest"), {"sample", "manifest"})
            file.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify(root, "manifest")


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.weights = self.root / "Weights"
        self.weights.mkdir()
        self.index = self.weights / "index.csv"
        self.files = [self.weights / f"model_{i}.pt" for i in range(5)]
        for i, file in enumerate(self.files):
            file.write_bytes(bytes([i]))
        self.index.write_text("file,export_sha256\n" + "".join(
            f"Weights/{file.name},{checksum(file)}\n" for file in self.files), encoding="utf-8")
        self.records = self.root / "RECORDS.sha256"
        self.manifest("RECORDS.sha256", [self.index])
        self.manifest("SHA256SUMS.txt", [self.index, self.records])

    def manifest(self, name, paths):
        lines = [f"{checksum(p)}  {p.relative_to(self.root).as_posix()}\n" for p in paths]
        (self.root / name).write_text("".join(lines), encoding="utf-8")

    def check(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            verify_release(self.root, **kwargs)

    def test_checkout_and_weight_release(self):
        self.check()
        with self.assertRaisesRegex(FileNotFoundError, "FDP-Det-weights.zip"):
            self.check(require_weights=True)
        self.manifest("WEIGHTS.sha256", self.files)
        self.check(require_weights=True)

    def test_export_must_match_index_even_if_manifest_changed(self):
        self.files[0].write_bytes(b"changed")
        self.manifest("WEIGHTS.sha256", self.files)
        with self.assertRaisesRegex(ValueError, "WEIGHTS.sha256"):
            self.check(require_weights=True)

    def test_record_manifest_is_required(self):
        self.records.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "RECORDS.sha256"):
            self.check()

    def test_record_manifest_must_agree_with_main_list(self):
        self.records.write_text("0" * 64 + "  Weights/index.csv\n", encoding="utf-8")
        self.manifest("SHA256SUMS.txt", [self.index, self.records])
        with self.assertRaisesRegex(ValueError, "RECORDS.sha256"):
            self.check()
