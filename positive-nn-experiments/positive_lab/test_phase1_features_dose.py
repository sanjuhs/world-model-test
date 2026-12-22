"""Checks for the secondary equal-length intervention only."""
import unittest

import torch

from .phase1_features_dose import equalize


class DoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_silent_arm_and_exact_pair_energy(self):
        h = torch.tensor([[2., 0.], [-3., 1.], [0., 0.]])
        masks = torch.eye(2).view(1, 1, 2, 2).expand(3, 1, 2, 2)
        down = torch.tensor([[1., 0.], [0., 2.]])
        reduced, shared, original = equalize(h, masks, down)
        self.assertTrue((reduced <= masks).all())
        energy = ((h[:, None, None] * reduced) @ down).square().sum(-1)
        torch.testing.assert_close(energy[..., 0], energy[..., 1])
        torch.testing.assert_close(shared.flatten(), torch.tensor([0., 4., 0.], dtype=torch.float64))
        self.assertTrue((shared <= original).all())

    def test_whole_vector_cancellation(self):
        h = torch.ones(1, 4)
        masks = torch.tensor([[[[1., 1., 0., 0.], [0., 0., 1., 1.]]]])
        down = torch.tensor([[1., 0.], [-1., 0.], [1., 0.], [1., 0.]])
        reduced, shared, original = equalize(h, masks, down)
        self.assertEqual(reduced.abs().sum().item(), 0.)
        self.assertEqual(shared.item(), 0.)
        self.assertEqual(original.item(), 2.)


if __name__ == '__main__':
    unittest.main()
