"""Synthetic and train-only checks for Track C."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

import torch

from . import phase05_binding as b, phase05_binding_report as report


class BindingFactorial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows = list(itertools.islice(b.base.data.training(101, mixed=True), 6))
        cls.ids, cls.ns, cls.y = next(b.base.pack(cls.rows))

    def test_factorial_shares_initialization_except_ties(self):
        master = b.build('nonneg_asym')
        torch.manual_seed(9)
        rng = torch.random.get_rng_state()
        for kind, (heads, vo) in b.DESIGNS.items():
            with self.subTest(kind=kind):
                net = b.build(kind)
                self.assertTrue(net.strict)
                self.assertEqual(net.bank_sha256, master.bank_sha256)
                self.assertTrue(torch.equal(net.embedding, master.embedding))
                self.assertTrue(torch.equal(net.read, master.read))
                self.assertTrue(torch.equal(net.pos0, master.pos0))
                for x, ref in zip(net.layers, master.layers):
                    for key in ('q', 'v', 'up', 'att_gate', 'mlp_gate'):
                        self.assertTrue(torch.equal(getattr(x, key), getattr(ref, key)))
                    for i, block in enumerate(x.k.chunk(4, 1)):
                        source = ref.q if i in heads else ref.k
                        self.assertTrue(torch.equal(block, source.chunk(4, 1)[i]))
                    self.assertTrue(torch.equal(x.o, ref.v.T if vo else ref.o))
                    self.assertEqual(hasattr(x, 'w'), not vo)
                self.assertEqual(sum(p.numel() for p in net.parameters()),
                                 271038 - 8*64*(16*len(heads) + 64*vo))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_ties_share_gradients(self):
        for kind, (heads, vo) in b.DESIGNS.items():
            block = b.build(kind).layers[0]
            (block.k.sum() + block.o.sum()).backward()
            q_grad = block.q.grad if heads else torch.zeros_like(block.q)
            for i, grad in enumerate(q_grad.chunk(4, 1)):
                self.assertTrue(torch.all(grad == int(i in heads)))
            if len(heads) < 4:
                self.assertTrue(torch.all(block.free_k.grad == 1))
            self.assertTrue(torch.all((block.v if vo else block.w).grad == 1))

    def test_hybrid_masks_and_counterbalance(self):
        a, c = (b.DESIGNS[k][0] for k in ('hybrid_03', 'hybrid_12'))
        self.assertEqual(sorted(a+c), list(b.ALL))
        for heads in (a, c):
            self.assertEqual(sum(h % 2 for h in heads), 1)
        mask = b.build('hybrid_03').pos0
        self.assertTrue(torch.all(mask[:, 0, 0] == 1))
        self.assertTrue(torch.all(mask[:, 1, 1] == torch.tensor([1, 0, 1, 0])))
        self.assertTrue(torch.all(mask[:, 0, 1] == 0))

    def test_causality_and_projection(self):
        for kind in b.KINDS:
            with self.subTest(kind=kind):
                net = b.build(kind)
                logits = b.base.predict(net, self.ids, self.ns)
                first = net(self.ids[:1, :self.ns[0]])[0, -1]
                torch.testing.assert_close(first, logits[0], rtol=1e-5, atol=3e-5)
                logits.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in net.parameters()))
                net.constrain()
                b.verify_weights(net)
                if net.strict:
                    self.assertTrue((logits >= 0).all())
                    for block in net.layers:
                        torch.testing.assert_close(block.o.norm(dim=1), torch.ones(64))

    def test_no_hidden_budget_reset(self):
        self.assertEqual((b.PASS, b.STEPS), (1561, 3122))
        self.assertAlmostEqual(b.learning_rate(100), .003)
        self.assertAlmostEqual(b.learning_rate(b.STEPS), .00075)
        self.assertLess(b.learning_rate(b.PASS+1), b.learning_rate(b.PASS))
        with self.assertRaises(ValueError):
            b.learning_rate(3123)

    def test_validation_only_and_complete_scenes(self):
        d = b.base.data
        with patch.object(d, 'heldout') as gen, patch.object(report.errors, 'cycle_owners', return_value=[]):
            gen.side_effect = lambda n, **kw: {f: [((), 0)]*(900*n) for f in d.FRAMES}
            report.validation()
            self.assertEqual(gen.call_args_list, [call(n, mixed=True, split='val') for n in (2, 3, 4)])
        logits = torch.zeros(12, 61)
        logits[4, 1] = 1
        summary = report.summarize([((), 0)] * 12, logits, 3)
        self.assertEqual((summary['scenes'], summary['correct']), (1, 11))

    def test_missing_or_mismatched_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as root, patch.object(b, 'OUT', Path(root)):
            kind = 'nonneg_asym'
            net = b.build(kind)
            rec = dict(spec=b.specification(kind, net), history=[dict(step=b.PASS)],
                       examples=99900, input_tokens=2097576)
            pt = b.path(kind, b.PASS)
            with self.assertRaises(FileNotFoundError):
                b.load(kind, b.PASS)
            torch.save(dict(record=rec, weights=net.state_dict(), optimizer=None), pt)
            meta = dict(rec, sha256=b.base.digest(pt))
            pt.with_suffix('.json').write_text(json.dumps(meta))
            restored, _, _ = b.load(kind, b.PASS)
            self.assertTrue(torch.equal(restored.embedding, net.embedding))
            meta['spec']['seed'] = 202
            pt.with_suffix('.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                b.load(kind, b.PASS)

    def test_factorial_signs_and_incomplete_queue(self):
        rows = [dict(kind=k, primary=x) for k, x in zip(b.DESIGNS, (.1, .7, .2, .9))]
        self.assertIsNone(report.factorial(rows[:3]))
        result = report.factorial(rows)
        self.assertAlmostEqual(result['qk_effect_vo_tied'], .7)
        self.assertAlmostEqual(result['vo_effect_qk_free'], .1)
        self.assertAlmostEqual(result['interaction'], .1)


if __name__ == '__main__':
    unittest.main()
