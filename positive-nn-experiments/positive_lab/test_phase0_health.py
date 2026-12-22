"""Small synthetic diagnostics, independent of any trained checkpoints."""
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from curriculum.loader import IGNORE
from . import phase0_health as health
from . import phase0_model


class ProbeNet(torch.nn.Module):
    """Layer two remembers the second input. Layer three has no attention effect."""
    def __init__(self):
        super().__init__()
        self.dim = 2
        self.layers = [SimpleNamespace(v=torch.eye(2), o=torch.eye(2)) for _ in range(3)]

    def encode(self, x, means=None):
        means = means or {}
        a = x.new_zeros((*x.shape, 2), dtype=torch.float32)
        b = torch.stack([x[:, 1] == 4, x[:, 1] == 5], -1).float()
        a[:, 1:] = b[:, None]
        b = means.get(1, a).expand_as(a)
        c = means.get(2, torch.zeros_like(b)).expand_as(a)
        return [a, b, b+c], [(None, None, update) for update in [a, a, c]]

    def logits(self, state):
        return state * 4.


def fixture():
    rows = []
    for i, mode in enumerate(('lm', 'lm', 'qa')):
        x = np.array([2, 4+i%2, *range(6, 14)])
        y = np.full_like(x, IGNORE)
        y[-1] = i % 2
        rows.append(('src', 1, mode, x, y))
    probe = health.long_context.suffix_probe(rows, 8)[0]
    x, y = (torch.from_numpy(np.stack([row[i] for row in rows])) for i in (3, 4))
    batch = x, y, torch.tensor([True, True, False])
    baseline = dict(all=dict(tokens=3, ppl=20.), prose=dict(tokens=2, ppl=5.))
    return probe, batch, baseline


class HealthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_entropy_of_uncentered_energy(self):
        gram = torch.ones(8, 3).T @ torch.ones(8, 3)
        self.assertAlmostEqual(health.geometry(gram)['rank'], 1.)
        self.assertAlmostEqual(health.geometry(gram)['top_energy'], 1.)
        self.assertAlmostEqual(health.geometry(torch.eye(7))['rank'], 7.)
        self.assertEqual(health.geometry(torch.zeros(2, 2))['rank'], 0.)

    def test_effective_operator_instead_of_factor(self):
        m = torch.diag(torch.tensor([2., 1.]))
        p = 16/17
        expected = math.exp(-p*math.log(p) - (1-p)*math.log(1-p))
        self.assertAlmostEqual(health.vo_rank(SimpleNamespace(vo=m)), expected)
        self.assertAlmostEqual(health.vo_rank(SimpleNamespace(v=m, o=m.T)), expected)
        self.assertAlmostEqual(health.vo_rank(SimpleNamespace(v=m, o=m.inverse())), 2.)

    def test_calibration_weighted_by_scored_tokens(self):
        _, (x, y, _), _ = fixture()
        y[0, 2:] = 0
        means, n = health.fit_means(ProbeNet(), [(x[:1], y[:1]), (x[1:2], y[1:2])])
        self.assertEqual(set(means), {1, 2})
        self.assertEqual(n, 9)
        torch.testing.assert_close(means[1], torch.tensor([8/9, 1/9]))
        with self.assertRaises(ValueError):
            health.fit_means(ProbeNet(), [(x, y.fill_(IGNORE))])

    def test_fixed_constants_and_matched_suffix(self):
        probe, batch, baseline = fixture()
        x, y, _ = batch
        result = health.evaluate(ProbeNet(), [(x[:2], y[:2])], [batch], baseline=baseline,
                                 probe=probe, also_l3=True)
        json.dumps(result, allow_nan=False)
        self.assertAlmostEqual(result['ppl'], 1 + math.exp(-4), places=6)
        self.assertAlmostEqual(result['delta_ce'], math.log(2) - result['ce'], places=6)
        self.assertEqual(result['delta_ce_l3'], 0.)
        self.assertAlmostEqual(result['gain8'], 4., places=6)
        self.assertAlmostEqual(result['prose_gain8'], 4., places=6)
        self.assertAlmostEqual(result['state_top_energy'], 2/3)
        self.assertEqual(result['suffix8']['total']['n'], 2)
        self.assertEqual(result['targets'], 3)

    def test_all_decoders_accept_replacement_and_preserve_weights(self):
        torch.manual_seed(1)
        probe, batch, baseline = fixture()
        for kind in phase0_model.KINDS:
            with self.subTest(kind=kind):
                net = phase0_model.Phase0LM(kind, 16, dim=16, heads=1, layers=3, length=10)
                before = {k: v.clone() for k, v in net.state_dict().items()}
                result = health.evaluate(net, [batch], [batch], baseline=baseline, probe=probe)
                json.dumps(result, allow_nan=False)
                torch.testing.assert_close(before, net.state_dict(), rtol=0., atol=0.)
                self.assertEqual(result['min_deep_vo_rank'], min(result['vo_ranks'][1:]))
                means, _ = health.fit_means(net, [batch])
                x, y, _ = batch
                state, traces = net.encode(x, means)
                for i, m in means.items():
                    torch.testing.assert_close(traces[i][2], m.expand_as(traces[i][2]))
                loss = torch.nn.functional.cross_entropy(net.logits(state[-1][y != IGNORE]), y[y != IGNORE])
                self.assertAlmostEqual(float(loss.detach()), result['ce'] + result['delta_ce'], places=5)

    def test_incomplete_validation_is_rejected(self):
        probe, batch, baseline = fixture()
        baseline['all']['tokens'] += 1
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            health.evaluate(ProbeNet(), [batch], [batch], baseline=baseline, probe=probe)

    def test_gates_and_boundary_values(self):
        ok = dict(ppl=54., prose_ppl=29., bigram_ppl=70., bigram_prose_ppl=42.,
                  min_deep_vo_rank=5.01, delta_ce=.151, state_rank=10.01, gain8=.020, prose_gain8=.0001)
        self.assertTrue(all(health.gates(ok).values()))
        for key, value in dict(ppl=55., prose_ppl=30., bigram_ppl=54., bigram_prose_ppl=29.,
                               min_deep_vo_rank=5., delta_ce=.15, state_rank=10., gain8=.0199,
                               prose_gain8=0.).items():
            with self.subTest(key=key):
                self.assertEqual(sum(health.gates({**ok, key: value}).values()), 2)

    def test_reference_loader_excludes_test_splits(self):
        seen = []
        def batches(stage, split, **kwargs):
            seen.append((stage, split))
            return iter(())
        with patch.object(health.loader, 'batches', batches):
            list(health.calibration_v1())
        self.assertEqual(seen, [(i, 'train') for i in range(1, 5)])


if __name__ == '__main__':
    unittest.main()
