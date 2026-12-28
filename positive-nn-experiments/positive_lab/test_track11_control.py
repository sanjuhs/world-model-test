"""The matched arm changes only the nonnegative projection after optimizer steps."""
import unittest

import torch

from .track11_real_arch import build_t11_model, grow_layers_v2_


class SignedControlTests(unittest.TestCase):
    def test_same_initial_function_and_different_projection(self):
        semi, m = build_t11_model('t11_semi_swiglu_15m', vocab=128, max_seq=32)
        signed, s = build_t11_model('t11_signed_relu_15m', vocab=128, max_seq=32)
        self.assertEqual(m['parameters'], s['parameters'])
        self.assertTrue(m['semi'])
        self.assertFalse(s['semi'])
        self.assertFalse(s['strict'])
        x = torch.arange(32).view(2, 16)
        with torch.no_grad():
            for name, v in semi.state_dict().items():
                self.assertTrue(torch.equal(v, signed.state_dict()[name]), name)
            torch.testing.assert_close(semi(x), signed(x), atol=0, rtol=0)
            for net in (semi, signed):
                net.layers[3].w_down[0, 0] = -1
                net.constrain()
                grow_layers_v2_(net, 4, 6)
                for layer in net.layers[3:6]:
                    torch.testing.assert_close(layer.w_down.norm(dim=0), torch.ones(net.d_model))
                    if net.semi:
                        self.assertEqual(float(layer.w_down[0, 0]), 0.)
                    else:
                        self.assertLess(float(layer.w_down[0, 0]), 0.)
            self.assertFalse(torch.equal(semi(x), signed(x)))
