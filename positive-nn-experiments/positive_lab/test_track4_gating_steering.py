"""Unit tests for Track 4A MLP zero-ablation masking and Track 4B strictly nonnegative steering."""
from __future__ import annotations

import unittest
import torch

from positive_lab import track2_architectures as t2a
from positive_lab import track4_gating as t4g
from positive_lab import track4_steering as t4s


class Track4GatingSteeringTests(unittest.TestCase):
    def test_encode_with_mlp_mask_identity_ablation_and_nonneg(self) -> None:
        torch.manual_seed(29)
        x = torch.randint(0, 256, (2, 16))
        for arm in ('t2_signed_relu', 't2_semi_down', 't2_nonneg_phase0_s3', 't2_nonneg_divgate_pgd', 't2_nonneg_dualrail_cp_pgd'):
            net, meta = t2a.build_arm(arm, 101, vocab=2048, length=128, layers=6)
            net.eval()
            with torch.inference_mode():
                st_ref, _ = net.encode(x)
                st_none, hs = t4g.encode_with_mlp_mask(net, x, None)
                torch.testing.assert_close(st_ref[-1], st_none[-1], atol=1e-5, rtol=1e-5)

                ones = [torch.ones(h.size(-1)) for h in hs]
                st_ones, _ = t4g.encode_with_mlp_mask(net, x, ones)
                torch.testing.assert_close(st_ref[-1], st_ones[-1], atol=1e-5, rtol=1e-5)

                # Zeroing first half of layer 0 units changes output and preserves nonnegativity.
                half = [torch.ones(h.size(-1)) for h in hs]
                half[0][:half[0].numel() // 2] = 0.0
                st_abl, _ = t4g.encode_with_mlp_mask(net, x, half)
                diff = float((st_ref[-1] - st_abl[-1]).abs().max())
                self.assertGreater(diff, 1e-4, f'Zeroing MLP units had no effect on {arm}')
                if meta['strict']:
                    lg = net.logits(st_abl[-1])
                    self.assertGreaterEqual(float(st_abl[-1].min()), 0.0)
                    self.assertGreaterEqual(float(lg.min()), 0.0)

    def test_positive_steering_preserves_nonnegativity_and_zero_sub(self) -> None:
        torch.manual_seed(31)
        x = torch.randint(0, 256, (2, 10))
        net, _ = t2a.build_arm('t2_nonneg_dualrail_cp_pgd', 101, vocab=2048, length=128, layers=6)
        net.eval()
        with torch.inference_mode():
            st, _ = net.encode(x)
            last = st[-1][:, -1]
            v = torch.rand(last.size(-1)).clamp_min(1e-6)
            v = v / v.norm()
            same = t4s.apply_positive_steering(net, last, v, 0.0)
            torch.testing.assert_close(same, last, atol=0.0, rtol=0.0)
            steered = t4s.apply_positive_steering(net, last, v, 1.5)
            self.assertGreaterEqual(float(steered.min()), 0.0)
            lg = net.logits(steered)
            self.assertGreaterEqual(float(lg.min()), 0.0)
            self.assertGreater(float((steered - last).abs().max()), 1e-3)


if __name__ == '__main__':
    unittest.main()
