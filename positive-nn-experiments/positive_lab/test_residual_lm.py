import unittest

import torch

from . import residual_lm as r
from .hill_lm import HillLM, ForwardAudit


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matched_weights_and_reference(self):
        ids = torch.randint(100, (4, 12))
        for arm in r.SETTINGS:
            torch.manual_seed(101)
            net = r.ResidualLM(arm, 64, 2)
            torch.manual_seed(101)
            baseline = HillLM("linear_C", 64, 2)
            self.assertEqual(set(net.state_dict()), set(baseline.state_dict()))
            for name, val in net.state_dict().items():
                self.assertTrue(torch.equal(val, baseline.state_dict()[name]))
            for block in net.layers:
                block.scale, block.divide = 1., False
            self.assertTrue(torch.equal(net(ids), baseline(ids)))

    def test_growth_and_gradient(self):
        ids = torch.randint(100, (4, 12))
        for arm in r.SETTINGS:
            model = r.ResidualLM(arm, 64, 2)
            before = model(ids)
            model.grow()
            self.assertTrue(torch.equal(before, model(ids)))
            self.assertTrue(all((b.scale, b.divide) == r.SETTINGS[arm] for b in model.layers))
            model.gain.fill_(1.)
            model.train()
            loss = model(ids).mean()
            loss.backward()
            self.assertTrue(all(torch.isfinite(x.grad).all() for x in model.parameters()))
            self.assertTrue(all(x.grad.abs().sum() > 0 for x in model.parameters()))
            next_ids = ids.clone()
            next_ids[:, 6:] = 1
            with torch.no_grad(), ForwardAudit() as audit:
                x, y = model(ids), model(next_ids)
            self.assertTrue(torch.equal(x[:, :6], y[:, :6]))
            self.assertIn("matmul", audit.ops)
            self.assertIn("div", audit.ops)

    def test_suppression(self):
        u = torch.ones(1, 2)
        v = torch.tensor([[1., 0.]])
        self.assertLess(r.merge(u, v, True)[0, 0], r.merge(u, v, True)[0, 1])
        self.assertGreater(r.merge(u, v, False)[0, 0], r.merge(u, v, False)[0, 1])
