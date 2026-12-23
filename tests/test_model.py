"""CPU tests with synthetic inputs and no pretrained weights."""

import unittest

import torch
from torch.nn import functional as F
from ultralytics.cfg import get_cfg

from fdpdet import CLASSES
from fdpdet.model import build_model
from fdpdet.modules import DGT, HFSE, PCD
from fdpdet.training import separate_text_parameters


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        gen = torch.Generator().manual_seed(42)
        cls.text = F.normalize(torch.randn(len(CLASSES), 512, generator=gen), dim=1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_shared_initialization(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                baseline = build_model("yolo11n", seed)
                fdp = build_model("fdp-det", seed, text=self.text)
                self.assertEqual(sum(p.numel() for p in baseline.parameters()), 2591790)
                self.assertEqual(sum(p.numel() for p in fdp.parameters()), 2675834)
                state = fdp.state_dict()
                for name, value in baseline.state_dict().items():
                    _, index, suffix = name.split(".", 2)
                    i = int(index)
                    # HFSE and the P4 tap each insert one graph node.
                    j = i + int(i >= 7) + int(i >= 14)
                    self.assertTrue(torch.equal(value, state[f"model.{j}.{suffix}"]), name)

    def test_forward(self):
        model = build_model("fdp-det", 42, text=self.text).eval()
        self.assertIsInstance(model.model[7], HFSE)
        self.assertIsInstance(model.model[16], DGT)
        self.assertIsInstance(model.model[25], PCD)
        self.assertEqual(model.model[16].f, [15, 4])
        self.assertEqual(model.model[25].f, [18, 21, 24])
        with torch.inference_mode():
            pred, levels = model(torch.zeros(1, 3, 640, 640))
        self.assertEqual(tuple(pred.shape), (1, 14, 8400))
        self.assertEqual([x.shape[-1] for x in levels], [80, 40, 20])
        self.assertTrue(torch.isfinite(pred).all())

    def test_odd_shapes_and_initial_upsampling(self):
        x = torch.ones(2, 16, 13, 17)
        self.assertEqual(HFSE(16)(x).shape, x.shape)
        shallow = torch.ones(2, 16, 25, 34)
        actual = DGT(16, 16)([x, shallow])
        expected = F.interpolate(x, size=shallow.shape[-2:], mode="nearest")
        self.assertTrue(torch.equal(actual, expected))

    def test_loss_and_text_group(self):
        model = build_model("fdp-det", 42, text=self.text).train()
        model.args = get_cfg()
        head = model.model[-1]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, weight_decay=0.0005)
        separate_text_parameters(optimizer, head)
        self.assertEqual(optimizer.param_groups[-1]["weight_decay"], 0.0)
        self.assertEqual(set(optimizer.param_groups[-1]["params"]), set(head.text_parameters()))
        enrolled = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(set(enrolled), set(model.parameters()))
        self.assertEqual(len(enrolled), len(set(enrolled)))
        self.assertFalse(head.class_text.requires_grad)

        # Exercise the projection gradients beyond the zero-gain initialization.
        with torch.no_grad():
            head.score_gain.fill_(0.1)
            model.model[16].residual_gain.fill_(0.1)
        loss, _ = model({
            "img": torch.rand(2, 3, 128, 128, generator=torch.Generator().manual_seed(42)),
            "batch_idx": torch.tensor([0, 1]),
            "cls": torch.tensor([[2.0], [1.0]]),
            "bboxes": torch.tensor([[0.5, 0.4, 0.3, 0.2], [0.3, 0.6, 0.1, 0.2]]),
        })
        loss.sum().backward()
        for param in (model.model[7].gain, model.model[16].residual_gain, *head.text_parameters()):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)
