"""Checks on synthetic inputs. No corpus access."""
import unittest

import numpy as np
import torch

from curriculum.loader import IGNORE
from .context_check import Probe, bigram_control, evaluate, make_probe, metrics
from .progression import ProgressiveLM


def item(prefix, target, source='s', lesson=1, mode='qa', token=8):
    return (source, lesson, mode, np.array([2, prefix, token]),
            np.array([prefix, IGNORE, target]))


class ContextCheckTests(unittest.TestCase):
    def test_matching(self):
        rows = [item(4, 5), item(6, 5), item(6, 5), item(4, 5, source='other'),
                item(4, 5, lesson=2), item(4, 5, mode='lm'), item(4, 5, token=9),
                ('s', 1, 'qa', np.array([2, 8]), np.array([8, 5]))]
        p = make_probe(rows)
        self.assertEqual(p.metadata['matched'], 3)
        self.assertEqual(p.metadata['identical_label'], 3)
        self.assertEqual(p.metadata['identical_prefix'], 1)
        np.testing.assert_array_equal(np.sort(p.perm), np.arange(3))
        self.assertTrue((p.perm != np.arange(3)).all())
        np.testing.assert_array_equal(p.perm, make_probe(rows).perm)

    def test_bigram_exactly_invariant(self):
        p = make_probe([item(4, 5), item(6, 7), item(4, 7, token=9), item(6, 5, token=9)])
        r = bigram_control(p, np.array([8, 5, 8, 5, 3, 9, 7, 3]), vocab=10)
        self.assertEqual(r['gain'], 0.)
        self.assertEqual(r['actual'], r['permuted'])
        self.assertEqual(p.metadata['identical_label'], 0)

    def test_uses_inverse_permutation_for_confident_predictions(self):
        p = Probe([], np.array([8]*3), np.array([4, 5, 6]), np.array(['qa']*3),
                  np.ones(3, int), np.array([1, 2, 0]), {})
        # Only label 0 has a confident correct prediction. It moves to prefix 2.
        # Prefix 1 predicts that label too, so a forward lookup would miss the loss.
        r = metrics(p, np.array([1., 1., 1.]), np.array([2., 3., 4.]),
                    np.array([4, 4, 6]), np.array([1., 2., .9]))['total']
        self.assertEqual(r['gain'], 2.)
        self.assertEqual((r['high'], r['lost']), (1, 1))

    def test_causal_scores_match_direct_calculation(self):
        torch.manual_seed(1)
        net = ProgressiveLM('B', 8, 2).eval()
        rows = [item(4, 5), item(6, 7)]
        p = make_probe(rows)
        r = evaluate(net, p)['total']
        with torch.inference_mode():
            x = torch.tensor([[2, 4, 8, 5], [2, 6, 8, 7]])
            lp = net(x)[:, 2].log_softmax(-1)
            a = -(lp[0, 5] + lp[1, 7]).item()/2
            b = -(lp[0, 7] + lp[1, 5]).item()/2
        self.assertAlmostEqual(r['actual'], a, places=5)
        self.assertAlmostEqual(r['permuted'], b, places=5)


if __name__ == '__main__':
    unittest.main()
