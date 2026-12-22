"""Synthetic controls for the LM that ties Q and K while leaving V/O free."""
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import phase1_strict as exp
from . import phase1_strict_score as score
from .phase0_model import Phase0LM


class StrictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.ref = self.network()
        self.net = exp.tie(copy.deepcopy(self.ref))
        self.x = torch.tensor([[2, 4, 5, 6, 7], [2, 8, 6, 9, 0]])
        self.y = torch.tensor([[4, 5, 6, 7, 3], [-100, 6, 9, 3, -100]])

    def network(self):
        torch.manual_seed(101)
        net = Phase0LM('nonneg_asym', 19, dim=32, layers=3, heads=2, length=8)
        with torch.no_grad():
            net.bias.copy_(torch.arange(19).log1p())
        return net

    def test_identical_initialization_except_k_and_direct_o(self):
        for key, p in self.ref.state_dict().items():
            other = self.net.state_dict()[key]
            self.assertEqual(torch.equal(p, other), not key.endswith('.k'))
        for layer in self.net.layers:
            self.assertIs(layer.q, layer.k)
            self.assertIsNot(layer.v, layer.o)
            self.assertFalse(layer.cp)
            self.assertFalse(torch.equal(layer.v.T, layer.o))
        self.assertEqual(sum(p.numel() for p in self.ref.parameters()) -
                         sum(p.numel() for p in self.net.parameters()), 3*32*32)
        with self.assertRaises(ValueError):
            exp.tie(self.net)

    def test_backward_accumulates_query_and_key_gradients(self):
        # Equal initial values without sharing give separate partial derivatives.
        with torch.no_grad():
            for b in self.ref.layers:
                b.k.copy_(b.q)
        keep = self.y != -100
        self.assertTrue(torch.equal(self.ref(self.x), self.net(self.x)))
        for net in (self.ref, self.net):
            F.cross_entropy(net(self.x)[keep], self.y[keep], label_smoothing=.03).backward()
        for free, tied in zip(self.ref.layers, self.net.layers):
            self.assertGreater(free.k.grad.norm(), 0.)
            self.assertGreater(free.q.grad.norm(), 0.)
            self.assertIs(tied.q.grad, tied.k.grad)
            torch.testing.assert_close(tied.q.grad, free.q.grad + free.k.grad, rtol=1.e-5, atol=1.e-7)
            torch.testing.assert_close(tied.v.grad, free.v.grad)
            torch.testing.assert_close(tied.o.grad, free.o.grad)

    def test_save_restore_preserves_sharing_and_rejects_disagreement(self):
        data = io.BytesIO()
        torch.save(self.net.state_dict(), data)
        data.seek(0)
        weights = torch.load(data, weights_only=True, map_location='cpu')
        fresh = exp.tie(self.network())
        exp.restore(fresh, weights)
        self.assertTrue(torch.equal(self.net(self.x), fresh(self.x)))
        for b in fresh.layers:
            self.assertIs(b.q, b.k)
        weights['layers.0.k'] = weights['layers.0.k'] + 1
        with self.assertRaisesRegex(ValueError, 'Mismatched Q/K'):
            exp.restore(fresh, weights)
        fresh.layers[1].k = torch.nn.Parameter(fresh.layers[1].q.detach().clone())
        with self.assertRaises(ValueError):
            exp.validate(fresh)

    def test_strict_forward_projection_and_causality(self):
        net = self.net
        with torch.no_grad():
            net.layers[0].q[0, 0] = -1
        with self.assertRaises(ValueError):
            exp.validate(net)
        net.constrain()
        opt = torch.optim.AdamW(net.parameters(), lr=.003, foreach=True)
        keep = self.y != -100
        F.cross_entropy(net(self.x)[keep], self.y[keep], label_smoothing=.03).backward()
        opt.step()
        net.constrain()
        exp.validate(net)
        self.assertEqual(len(opt.state), len(list(net.parameters())))
        states, traces = net.encode(self.x)
        for trace in traces:
            for v in trace:
                self.assertTrue(torch.isfinite(v).all() and v.min() >= 0)
        self.assertTrue(net.logits(states[-1]).min() >= 0)
        other = self.x.clone()
        other[:, 3:] += 1
        torch.testing.assert_close(net(other)[:, :3], net(self.x)[:, :3], atol=0, rtol=0)

    def test_budget_and_artifact_integrity(self):
        spec = dict(steps=3, targets=24, smoothing=.03, lr=.003)
        lr = lambda i: spec['lr'] * min(1., i/200) * (.55 + .45*math.cos(math.pi*i/3))
        ref = dict(history=[dict(step=i, targets=8*i, lr=lr(i)) for i in (1, 3)])
        def setup():
            return exp.tie(self.network()), spec, ref

        with tempfile.TemporaryDirectory() as folder, patch('builtins.print'), \
             patch.object(exp, 'OUT', Path(folder)), patch.object(exp, 'setup', setup), \
             patch.object(exp.base, 'data', return_value=[(self.x, self.y, None)]*3):
            exp.train()
            net, rec = exp.load()
            self.assertFalse(net.training)
            self.assertTrue(all(b.q is b.k for b in net.layers))
            self.assertEqual(exp.schedule(rec['history']), exp.schedule(ref['history']))
            path = Path(folder)/f'{exp.NAME}.json'
            original = path.read_bytes()
            bad = json.loads(original)
            bad['history'][-1]['targets'] -= 1
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                exp.load()
            path.write_bytes(original)
            ref['history'][-1]['lr'] /= 2
            with self.assertRaisesRegex(ValueError, 'Different training budget'):
                exp.load()

    def test_changed_answer_pairs_require_both_correct(self):
        families = [dict(answers=list('ab'), exact=[True, False]),
                    dict(answers=list('cdef'), exact=[True, True, False, True])]
        self.assertEqual(score.both_correct(families), dict(n=7, hits=3))
        families[0]['answers'] = ['a', 'a']
        with self.assertRaises(ValueError):
            score.both_correct(families)


if __name__ == '__main__':
    unittest.main()
