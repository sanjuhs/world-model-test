"""Fast paired-readout tests using a tiny synthetic stream only."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import phase05_readout as study
from .phase0_model import Phase0LM


class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.legacy = folder / 'legacy'
        self.legacy.mkdir()
        self.shape = dict(vocab=11, dim=16, layers=2, heads=1, length=5)
        x = torch.tensor([[2, 4, 5, 6], [2, 8, 9, 0]])
        y = torch.tensor([[4, 5, 6, 3], [-100, 9, 3, -100]])
        self.rows = [(x, y, None)] * 3
        self.defaults = dict(shape=self.shape, steps=3, targets=18, lr=.003)

        def init(spec):
            torch.manual_seed(spec['seed'])
            net = Phase0LM(spec['kind'], **spec['shape'])
            with torch.no_grad():
                net.bias.copy_(torch.arange(net.vocab).log1p())
            return net

        for obj, name, value in [
                (study, 'OUT', folder), (study.base, 'OUT', self.legacy),
                (study.base, 'STEPS', 3), (study.base, 'TARGETS', 18),
                (study.base, 'SHAPE', self.shape),
                (study.base, 'data', lambda: self.rows),
                (study.base, 'initialize', init),
                (study.base, 'specification', lambda k, s: dict(self.defaults, kind=k, seed=s))]:
            stack.enter_context(patch.object(obj, name, value))
        stack.enter_context(patch('builtins.print'))

    def test_cell_identity_and_frozen_zero(self):
        for kind in study.KINDS:
            paths = set()
            for bias in study.BIASES:
                for ls in study.SMOOTHING:
                    cell = kind, 101, bias, ls
                    paths.add(study.path_for(*cell))
                    spec = study.specification(*cell)
                    original = study.base.initialize(spec)
                    net = study.initialize(spec)
                    for name, p in net.named_parameters():
                        if name != 'bias' or bias == 'log1p_init':
                            self.assertTrue(torch.equal(p, original.get_parameter(name)))
                    self.assertEqual(net.bias.requires_grad, bias == 'log1p_init')
                    if bias == 'no_bias':
                        self.assertEqual(study.bias_range(net), [0., 0.])
                        net.bias[0] = 1.
                        with self.assertRaises(ValueError):
                            study.validate(net, spec)
            self.assertEqual(len(paths), 4)
        for k, b, ls in [('signed', 'no_bias', 0.), ('nonneg_cp', 'other', 0.),
                         ('nonneg_cp', 'no_bias', .2)]:
            with self.assertRaises(ValueError):
                study.path_for(k, 101, b, ls)

    def test_reuse_verified_baseline(self):
        for kind in study.KINDS:
            study.base.train(kind, 101)
            cell = kind, 101, 'log1p_init', 0.
            path = study.path_for(*cell)
            self.assertEqual(path.parent, self.legacy)
            old_bytes = path.read_bytes()
            old_meta = path.with_suffix('.json').read_bytes()
            study.train(*cell)
            net, rec = study.load(*cell)
            self.assertTrue(rec['spec']['reused_phase0'])
            self.assertTrue(net.bias.requires_grad)
            self.assertEqual(old_bytes, path.read_bytes())
            self.assertEqual(old_meta, path.with_suffix('.json').read_bytes())
            self.assertEqual(rec['sha256'], study.base.digest(path))
            path.write_bytes(old_bytes + b'tamper')
            with self.assertRaises(ValueError):
                study.load(*cell)

    def test_objective_mask_and_bias_after_save(self):
        for bias, ls in [('no_bias', 0.), ('no_bias', .03), ('log1p_init', .03)]:
            cell = 'nonneg_cp', 101, bias, ls
            before = study.initialize(study.specification(*cell))
            x, y, _ = self.rows[0]
            valid = y != -100
            logprob = before(x)[valid].log_softmax(-1)
            nll = -logprob.gather(1, y[valid].unsqueeze(1)).mean()
            expected = (1-ls)*nll - ls*logprob.mean()
            study.train(*cell)
            after, rec = study.load(*cell)
            self.assertFalse(after.training)
            self.assertAlmostEqual(rec['history'][0]['train_objective'], expected.item(), places=5)
            self.assertEqual(rec['history'][-1]['targets'], 18)
            self.assertEqual(rec['parameters'] - rec['trainable_parameters'],
                             11 if bias == 'no_bias' else 0)
            if bias == 'no_bias':
                self.assertEqual(rec['bias_range'], [0., 0.])
                self.assertFalse(after.bias.requires_grad)
            else:
                self.assertFalse(torch.equal(before.bias, after.bias))

    def test_only_bias_and_training_loss_differ_from_phase0(self):
        kind = 'nonneg_asym'
        for bias, ls in [('no_bias', 0.), ('no_bias', .03), ('log1p_init', .03)]:
            with self.subTest(bias=bias, smoothing=ls):
                cell = kind, 101, bias, ls
                study.train(*cell)
                observed, rec = study.load(*cell)
                original_init = study.base.initialize
                original_loss = F.cross_entropy

                def configure(spec):
                    net = original_init(spec)
                    if bias == 'no_bias':
                        net.bias.requires_grad_(False).zero_()
                    return net

                def loss(logits, targets):
                    return original_loss(logits, targets, label_smoothing=ls)

                # Run the original trainer with precisely the two substitutions
                # on the synthetic dataset, including its full optimizer group.
                with patch.object(study.base, 'initialize', configure), \
                     patch.object(study.base.F, 'cross_entropy', loss):
                    study.base.train(kind, 101)
                    expected, old = study.base.load(kind, 101)
                torch.testing.assert_close(observed.state_dict(), expected.state_dict(), rtol=0, atol=0)
                self.assertEqual(rec['history'][-1]['lr'], old['history'][-1]['lr'])
                (self.legacy / f'{kind}_101.pt').unlink()

    def test_resume_replays_identical_update_and_rejects_mismatches(self):
        cell = 'nonneg_asym', 101, 'no_bias', .03
        spec = study.specification(*cell)
        model = study.initialize(spec)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=.003, betas=(.9, .95), weight_decay=.01, foreach=True)
        x, y, _ = self.rows[0]
        valid = y != -100
        # First of three steps has cos(pi/3) = 0.5.
        optimizer.param_groups[0]['lr'] = .003/200 * (.55 + .45*.5)
        scores = model.logits(model.encode(x)[0][-1][valid])
        F.cross_entropy(scores, y[valid], label_smoothing=.03).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        model.constrain()
        progress = study.path_for(*cell).with_suffix('.resume.pt')
        saved = dict(spec=spec, weights=model.state_dict(), optimizer=optimizer.state_dict(),
                     history=[dict(step=1, targets=6, seconds=.1)])
        for bad in [dict(saved, spec=dict(spec, smoothing=0.)),
                    dict(saved, history=[dict(step=1, targets=9, seconds=.1)])]:
            study.base.save(progress, bad)
            with self.assertRaises(ValueError):
                study.train(*cell)
        study.base.save(progress, saved)
        study.train(*cell)
        resumed, _ = study.load(*cell)
        self.assertFalse(progress.exists())
        path = study.path_for(*cell)
        path.unlink()
        path.with_suffix('.json').unlink()
        study.train(*cell)
        clean, _ = study.load(*cell)
        torch.testing.assert_close(resumed.state_dict(), clean.state_dict(), rtol=0, atol=0)

    def test_reject_changes_to_record_or_checkpoint(self):
        cell = 'nonneg_asym', 101, 'log1p_init', .03
        study.train(*cell)
        path = study.path_for(*cell)
        meta = path.with_suffix('.json')
        original = meta.read_bytes()
        bad = json.loads(original)
        bad['history'][-1]['targets'] -= 1
        meta.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            study.load(*cell)
        meta.write_bytes(original)
        path.write_bytes(path.read_bytes() + b'tamper')
        with self.assertRaises(ValueError):
            study.load(*cell)


if __name__ == '__main__':
    unittest.main()
