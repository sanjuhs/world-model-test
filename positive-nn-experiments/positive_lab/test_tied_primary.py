"""Checks for the original-frame factor-tying comparison."""
import unittest
from unittest.mock import patch

import torch

from . import run, tied_primary as lab, tying


class TiedPrimaryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_tied_b_starts_from_c_and_uses_b_rule(self):
        torch.manual_seed(29)
        c = tying.build("C")
        torch.manual_seed(29)
        b = lab.model_factory("tied_B", 50, dim=48, layers=2)
        for key, p in c.state_dict().items():
            self.assertTrue(torch.equal(p, b.state_dict()[key]))
        ids = torch.randint(50, (8, 14))
        outputs, traces = b(ids)
        for layer, (h, _, _, _, _, z) in zip(b.layers, traces):
            self.assertTrue(layer.cp and layer.positive)
            self.assertFalse(layer.calibrated)
            sq = z.reshape(8, 14, -1, 8).square()
            torch.testing.assert_close(h, (sq / (.5 + sq.sum(-1, True))).reshape_as(h))
        self.assertTrue((outputs[-1] >= 0).all())
        result = lab.verify_nonnegative(b.eval(), ids)
        self.assertGreaterEqual(result["parameter_minimum"], 0)
        self.assertIn("matmul", result["floating_operations"])
        with torch.no_grad():
            b.embedding[0, 0] = -1.
        with self.assertRaises(ArithmeticError):
            lab.verify_nonnegative(b, ids)

    def test_audit_rejects_negative_intermediates(self):
        x = torch.tensor([1.])
        with self.assertRaises(ArithmeticError), lab.ForwardAudit():
            torch.relu(x - 2.)

    def test_tied_signed_has_signed_parameters_and_factors(self):
        model = lab.model_factory("tied_signed", 50, dim=48, layers=2)
        self.assertTrue(all(b.cp and not b.positive for b in model.layers))
        self.assertLess(model.embedding.min().item(), 0.)
        self.assertTrue(all(not hasattr(b, "down") and not hasattr(b, "k") for b in model.layers))
        saved = model.read.detach().clone()
        model.project()
        self.assertTrue(torch.equal(saved, model.read))

    def test_constructor_patch_is_local(self):
        old = run.Tiny
        with patch.object(run, "Tiny", lab.model_factory):
            m = run.Tiny("tied_B", 50, dim=48, layers=2)
            self.assertEqual(m.kind, "B")
        self.assertIs(old, run.Tiny)

    def test_decision_boundary(self):
        self.assertTrue(lab.strong(dict(pair=float(torch.tensor(.90)), accuracy=.95)))
        self.assertFalse(lab.strong(dict(pair=.899, accuracy=.96)))
        self.assertFalse(lab.strong(dict(pair=.90, accuracy=.9495)))


if __name__ == "__main__":
    unittest.main()
