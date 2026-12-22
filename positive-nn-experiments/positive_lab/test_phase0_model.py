"""Numerical invariants for the Phase 0 decoders and their training boundary."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import phase0_train as train
from . import phase0_layers as layers
from .phase0_model import Phase0LM, KINDS, STRICT, position_buffers


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(71)
        self.ids = torch.randint(0, 23, (3, 11))

    def test_projection_training_and_nonnegative_internal_arithmetic(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                net = Phase0LM(kind, 23, dim=32, layers=3)
                opt = torch.optim.AdamW(net.parameters(), lr=.01)
                for _ in range(2):
                    opt.zero_grad()
                    logits = net(self.ids)
                    F.cross_entropy(logits.flatten(0, 1), self.ids.flatten()).backward()
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in net.parameters()))
                    opt.step()
                    net.constrain()
                train.validate(net)
                states, traces = net.encode(self.ids)
                if net.strict:
                    self.assertTrue(all(t.min() >= 0 for row in traces for t in row))
                    self.assertTrue(net.logits(states[-1]).min() >= 0)
                    for block, (h, a, *_) in zip(net.layers, traces):
                        self.assertTrue((h.unflatten(-1, (-1, 8)).sum(-1) <= 1.000001).all())
                        self.assertTrue((a.triu(diagonal=1) == 0).all())
                        self.assertTrue((a[:, 1, 1:, 1:].diagonal(dim1=1, dim2=2) == 0).all())
                        self.assertTrue((a[:, 0].diagonal(dim1=1, dim2=2) > 0).all())
                        self.assertEqual(block.cp, kind == 'nonneg_cp')
                        self.assertEqual(hasattr(block, 'k'), not block.cp)
                        self.assertFalse(hasattr(block, 'down'))
                        self.assertTrue((block.att_gate >= 0).all() and (block.att_gate <= 1).all())
                else:
                    self.assertEqual(net.layers[0].up.shape[-1], 128)
                    self.assertTrue((net.layers[0].down < 0).any() == (kind == 'true_transformer'))
                y = self.ids.clone()
                y[0, -2:] = -100
                summary = layers.explain(net, [(self.ids, y, None)])
                self.assertEqual(summary['targets'], self.ids.numel()-2)
                for row in summary['layers']:
                    self.assertTrue(0 <= row['attention_mean_energy'] <= 1.00001)
                    self.assertTrue(math.isfinite(row['exit_ce']))

    def test_causal_and_context_compatibility(self):
        new = self.ids.clone()
        new[:, 6:] = (new[:, 6:] + 3) % 23
        for kind in KINDS:
            with self.subTest(kind=kind):
                short = Phase0LM(kind, 23, dim=32, layers=2, length=11)
                long = Phase0LM(kind, 23, dim=32, layers=2, length=256)
                long.load_state_dict(short.state_dict())
                torch.testing.assert_close(short(self.ids)[:, :6], short(new)[:, :6], rtol=0, atol=0)
                torch.testing.assert_close(short(self.ids), long(self.ids), rtol=0, atol=0)
                many = self.ids.repeat(1, 24)[:, :256]
                self.assertTrue(torch.isfinite(long(many)).all())
                with self.assertRaises(ValueError):
                    short(many)

    def test_heads_and_decay(self):
        for dim, heads in ((64, 4), (128, 8)):
            self.assertEqual(Phase0LM('nonneg_cp', 23, dim=dim, layers=1).heads, heads)
        prior, = position_buffers(256, 4, 16, True)
        self.assertTrue((prior >= 0).all())
        self.assertTrue((prior[:, -1, 1:-1] >= prior[:, -1, :-2]).all())
        self.assertTrue((prior[:, 0, 0] == 1).all())
        with self.assertRaises(ValueError):
            Phase0LM('nonneg_cp', 23, dim=64, heads=3)

    def test_threshold_variant_is_separate_and_bounded(self):
        for kind in STRICT:
            net = Phase0LM(kind, 23, layers=1, mlp='threshold')
            self.assertFalse(net.strict)
            layer = net.layers[0]
            with torch.no_grad():
                layer.rho[::2] = -1.
                layer.rho[1::2] = 2.
            net.constrain()
            self.assertTrue(((layer.rho >= .1) & (layer.rho <= .9)).all())
            net(self.ids).sum().backward()
            self.assertTrue(torch.isfinite(layer.rho.grad).all())
            self.assertTrue(layer.rho.grad.abs().sum() > 0)
            with self.assertRaises(ArithmeticError):
                train.validate(net)

    def test_unchanged_reinjection_and_zero_gate(self):
        for kind in KINDS:
            net = Phase0LM(kind, 23, dim=16, layers=3)
            states, traces = net.encode(self.ids)
            replay = net.encode(self.ids, {i: row[2] for i, row in enumerate(traces) if i})[0]
            torch.testing.assert_close(states, replay, atol=0., rtol=0.)
            if net.strict:
                with torch.no_grad():
                    net.layers[1].att_gate.zero_()
                self.assertEqual(net.encode(self.ids)[1][1][2].count_nonzero(), 0)

    def test_training_record_rejects_changes(self):
        shape = dict(vocab=23, dim=16, layers=2, heads=1, length=16)
        kind = 'nonneg_asym'
        spec = dict(seed=101, kind=kind, shape=shape, lr=.003)
        batches = [(self.ids, self.ids, None)] * 3
        with tempfile.TemporaryDirectory() as folder, patch.object(train, 'OUT', Path(folder)), \
             patch.object(train, 'SHAPE', shape), patch.object(train, 'STEPS', 3), \
             patch.object(train, 'TARGETS', 3*self.ids.numel()), patch.object(train, 'data', return_value=batches), \
             patch.object(train, 'specification', return_value=spec), patch('builtins.print'), \
             patch.object(train, 'initialize', side_effect=lambda s: Phase0LM(kind, **shape)):
            train.train(kind, 101)
            net, rec = train.load(kind, 101)
            self.assertEqual(rec['history'][-1]['targets'], 99)
            self.assertFalse(net.training)
            with (Path(folder)/'nonneg_asym_101.pt').open('ab') as f:
                f.write(b'changed')
            with self.assertRaises(ValueError):
                train.load(kind, 101)


if __name__ == '__main__':
    unittest.main()
