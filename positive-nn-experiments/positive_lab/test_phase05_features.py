"""Synthetic checks for the exploratory phase 0.5 MLP comparisons."""
import json
import unittest

import torch

from . import phase05_features as features
from .phase0_model import Phase0LM


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sign_and_scale_invariant_concentration(self):
        h = torch.tensor([[0., 1., -2.], [0., 0., 0.], [-1., -1., 0.]])
        down = torch.diag(torch.tensor([1., 1., .5]))
        a = features.magnitudes(h, down)
        result = features.participation(a)
        torch.testing.assert_close(result, torch.tensor([2., 0., 2.]))
        torch.testing.assert_close(a, features.magnitudes(5*h, down/5))

    def test_held_nouns_disjoint_balanced_and_reversed(self):
        fit, val = features.split(list(range(64)), 0)
        self.assertEqual(len(set(fit) | set(val)), 64)
        self.assertFalse(set(fit) & set(val))
        self.assertEqual((val, fit), features.split(list(range(64)), 1))
        for c in range(8):
            self.assertEqual(sum(i//8 == c for i in fit), 4)
            self.assertEqual(sum(i//8 == c for i in val), 4)

    def test_held_values_cannot_affect_matching_or_selection(self):
        labels = torch.arange(64)
        fit, val = features.split(labels.tolist(), 0)
        x = torch.zeros(64, 16)
        x[fit[:4], :4] = 1.
        x[fit[-4:], 4:8] = 1.
        a = features.masks(x, labels, fit, 0)
        x[val] = 100.
        self.assertEqual(a, features.masks(x, labels, fit, 0))
        self.assertEqual(a['selected'], [0, 1, 2, 3])
        self.assertEqual(set(a['control']), {4, 5, 6, 7})
        self.assertEqual(a['imbalance'], 0.)

    def test_noun_macro_averages_ignore_frequency(self):
        labels = torch.tensor([1, 1, 1, 2, 3, 4, 5])
        means = features.noun_means(labels.float(), labels, list(range(1, 6)))
        target, other = features.class_delta(means, 0)
        self.assertEqual((target.item(), other.item()), (2.5, 5.))
        with self.assertRaisesRegex(ValueError, 'Missing'):
            features.noun_means(labels, labels, [0, 1])

    def test_final_mlp_surgery_matches_forward_with_zero_rows(self):
        torch.manual_seed(31)
        for kind in features.KINDS:
            with self.subTest(kind=kind), torch.inference_mode():
                net = Phase0LM(kind, 48, dim=16, heads=1, layers=2, length=8).eval()
                ids = torch.randint(1, 48, (32, 6))
                y = torch.arange(32)
                state, traces = net.encode(ids)
                h, u = (traces[-1][i][:, -1] for i in (0, 4))
                clean = features.losses(net, state[-1][:, -1], y)
                selected = [2, 3, 6, 7]
                effect = features.intervene(net, h, u, clean, y, y.tolist(), 0, selected)
                net.layers[-1].down[selected] = 0.
                actual = features.losses(net, net.encode(ids)[0][-1][:, -1], y) - clean
                self.assertAlmostEqual(effect['ce']['target'], actual[:4].mean().item(), places=5)
                self.assertAlmostEqual(effect['ce']['other'], actual[4:].mean().item(), places=5)

    def test_sparsity_and_masks_on_synthetic_validation(self):
        torch.manual_seed(1)
        net = Phase0LM('semi_nonnegative', 80, dim=16, heads=1, layers=2, length=8).eval()
        ids = torch.randint(1, 80, (64, 2))
        col = torch.ones(64, dtype=torch.long)
        target = torch.arange(4, 68)
        y = torch.stack((torch.full_like(target, features.loader.IGNORE), target), 1)
        validation = [(ids, y, None)]
        meta = dict(ids=target.tolist(), classes=list('ABCDEFGH'), validation_tokens=64)
        before = {k:v.clone() for k, v in net.state_dict().items()}
        row = features.evaluate(net, meta, [(ids, col, target)], validation)
        torch.testing.assert_close(before, net.state_dict(), atol=0., rtol=0.)
        self.assertEqual(len(row['masks']), 16)
        json.dumps(row, allow_nan=False)
        for layer, trace in zip(row['layers'], net.encode(ids)[1]):
            self.assertAlmostEqual(layer['positive_fraction'], float((trace[0][:, 1] > 0).float().mean()))
            self.assertAlmostEqual(layer['positive_fraction'] + layer['zero_fraction'], 1.)
            self.assertEqual(layer['tokens'], 64)


if __name__ == '__main__':
    unittest.main()
