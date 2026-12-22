"""Synthetic checks for matched suffixes and the suffix-only negative control."""
import unittest

import numpy as np
import torch

from curriculum.loader import IGNORE
from .context_check import evaluate
from .long_context import suffix_control, suffix_probe
from .progression import ProgressiveLM


def item(prefix, gold, suffix=(8, 9, 10, 11), source='s', stage=1, mode='qa'):
    x = np.array([*prefix, *suffix], dtype=np.int64)
    y = np.full(len(x), IGNORE, dtype=np.int64)
    y[-1] = gold
    return source, stage, mode, x, y


class SuffixTests(unittest.TestCase):
    def test_exact_order_position_and_metadata(self):
        rows = [item([2, 4], 6), item([2, 5], 7), item([2, 4], 6),
                item([2, 4], 6, suffix=(9, 8, 10, 11)), item([2], 6),
                item([2, 4], 6, source='t'), item([2, 4], 6, stage=2),
                item([2, 4], 6, mode='lm'), item([], 6)]
        probe, suffixes = suffix_probe(rows, 4)
        self.assertEqual(probe.metadata['eligible'], len(rows)-1)
        self.assertEqual(probe.metadata['matched'], 3)
        self.assertEqual(probe.metadata['identical_prefix'], 1)
        self.assertEqual(probe.metadata['identical_label'], 1)
        np.testing.assert_array_equal(np.sort(probe.perm), np.arange(3))
        self.assertTrue((probe.perm != np.arange(3)).all())
        np.testing.assert_array_equal(probe.perm, suffix_probe(rows, 4)[0].perm)
        self.assertEqual(len(set(suffixes)), 1)

    def test_different_four_token_and_eight_token_groups(self):
        rows = [item([2, 4, 12, 13, 14, 15], 6), item([2, 5, 12, 13, 14, 15], 7),
                item([2, 4, 16, 13, 14, 15], 6)]
        self.assertEqual(suffix_probe(rows, 4)[0].metadata['matched'], 3)
        self.assertEqual(suffix_probe(rows, 8)[0].metadata['matched'], 2)

    def test_suffix_only_control(self):
        probe, suffixes = suffix_probe([item([2, 4], 6), item([2, 5], 7)], 4)
        train = np.array([8, 9, 10, 11, 6, 3, 8, 9, 10, 11, 6, 3])
        result = suffix_control(probe, suffixes, train, vocab=12)
        self.assertEqual(result['gain'], 0.)
        self.assertAlmostEqual(result['actual'], np.log(14) - .5*np.log(3))

    def test_eight_token_scores_match_direct_swaps(self):
        torch.manual_seed(7)
        net = ProgressiveLM('C', 8, 2).eval()
        rows = [item([2, 4, 12, 13, 14, 15], 6), item([2, 5, 12, 13, 14, 15], 7)]
        probe, _ = suffix_probe(rows, 8)
        results = evaluate(net, probe)['total']
        x = torch.from_numpy(np.stack([row[3] for row in rows]))
        with torch.inference_mode():
            lp = net(x)[:, -1].log_softmax(-1)
        self.assertAlmostEqual(results['actual'], -(lp[0, 6]+lp[1, 7]).item()/2, places=5)
        self.assertAlmostEqual(results['permuted'], -(lp[0, 7]+lp[1, 6]).item()/2, places=5)


if __name__ == '__main__':
    unittest.main()
