"""Run with python -m unittest discover -s tests. No data or DCU required."""
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engine import segmentation_loss, train


class LossTests(unittest.TestCase):
    def test_control_matches_bce_and_gradient(self):
        x = torch.tensor([0.2, -2., 3., 4.], requires_grad=True)
        y = torch.tensor([1., 0., 1., 0.])
        loss, logged = segmentation_loss(x, y, 0.)
        baseline = F.binary_cross_entropy_with_logits(x, y)
        self.assertEqual(loss.item(), baseline.item())
        self.assertEqual(logged.item(), baseline.item())
        self.assertFalse(logged.requires_grad)
        self.assertTrue(torch.equal(torch.autograd.grad(loss, x)[0],
                                    torch.autograd.grad(baseline, x)[0]))

    def test_batch_pooling_and_derivative(self):
        x = torch.zeros(2, 1, 1, 2, dtype=torch.double, requires_grad=True)
        y = torch.tensor([1., 0., 0., 0.], dtype=x.dtype).view_as(x)
        loss, logged = segmentation_loss(x, y, 1.)
        self.assertAlmostEqual((loss - logged).item(), 1 - (1 + 1e-6) / (3 + 1e-6))
        self.assertTrue(torch.autograd.gradcheck(lambda a: segmentation_loss(a, y, 1.)[0], (x,)))

    def test_empty_and_full_masks(self):
        for label in (0., 1.):
            x = torch.tensor([-1000., 0., 1000.], requires_grad=True)
            loss, _ = segmentation_loss(x, torch.full_like(x, label), 1.)
            self.assertTrue(torch.isfinite(loss))
            grad = torch.autograd.grad(loss, x)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad[1]) * (1 - 2 * label), 0)

    def test_invalid_weights_fail_before_training(self):
        for value in (-1., float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "dice_weight"):
                train({"dice_weight": value})
