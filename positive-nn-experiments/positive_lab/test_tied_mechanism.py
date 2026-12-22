"""Synthetic checks for equal-distance attention interventions."""
import unittest

import torch

from . import tied_mechanism as tm


class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(332)
        p = torch.rand(64, 2, 14, generator=rng)
        p[:, :, 13] = 0
        p[0, :, 3] = p[0, :, 8]
        p[1] = 0
        p[1, :, 8] = 1
        self.p = p / p.sum(-1, keepdim=True)

    def test_control_withholds_other_noun_and_matches_cost(self):
        p = self.p
        swap, divert = tm.blind_controls(p)
        tm.check_match(p, swap, divert)
        torch.testing.assert_close(swap[:, :, tm.SLOTS], p[:, :, tm.SLOTS[::-1]])
        torch.testing.assert_close((p - swap).clamp_min(0), (p - divert).clamp_min(0))
        self.assertTrue((divert[:, :, tm.SLOTS] <= p[:, :, tm.SLOTS]).all())
        self.assertTrue((divert[:, :, 13] == 0).all())
        self.assertTrue((divert[1, :, tm.PREFIX] == 1).all())
        self.assertTrue((divert[0] == p[0]).all())

    def test_permutation_independence(self):
        order = torch.arange(64).roll(7)
        for a, b in zip(tm.blind_controls(self.p), tm.blind_controls(self.p[order])):
            self.assertTrue(torch.equal(a[order], b))

    def test_donor_match(self):
        p = self.p
        donor = tm.mech.exchange(p, torch.arange(len(p)) ^ 1, [0, 1])
        shifted = tm.divert(p, tm.movement(p, donor)[0].float())
        tm.check_match(p, donor, shifted)
        with self.assertRaises(ArithmeticError):
            tm.check_match(p, donor, p)

    def test_unavailable_mass(self):
        with self.assertRaises(ValueError):
            tm.divert(self.p, torch.ones(64, 2))


if __name__ == "__main__":
    unittest.main()
