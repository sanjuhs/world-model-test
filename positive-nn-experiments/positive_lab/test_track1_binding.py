"""Unit tests for Track 1A & 1B models, strict invariants, masking, causality, and owner cycling."""
from __future__ import annotations

import unittest
import torch

from curriculum import varied_owners as data
from positive_lab import track1_binding as tb


class Track1BindingTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.x = torch.randint(0, len(data.VOCAB), (4, 24))

    def test_strict_nonnegativity_and_causality(self) -> None:
        for arm in ('t1b_nonneg_qk_all', 't1b_nonneg_rolesplit'):
            net, meta = tb.build_arm(arm, 101)
            self.assertTrue(meta['strict'])
            tb.verify_model_constraints(net, strict=True, semi=False)
            states, traces = net.encode(self.x, capture_attn=True)
            for p in net.parameters():
                self.assertGreaterEqual(float(p.min()), 0.0)
            for trace in traces:
                h, a, update, y, u, z = trace
                for tensor in (h, a, update, y, u, z):
                    self.assertTrue(torch.isfinite(tensor).all())
                    self.assertGreaterEqual(float(tensor.min()), 0.0)
                # Strict-past heads (1, 3) have zero diagonal weight for pos > 0.
                for head_idx in (1, 3):
                    diag = a[:, head_idx].diagonal(dim1=-2, dim2=-1)[:, 1:]
                    self.assertEqual(float(diag.abs().max()), 0.0)
            logits = net.logits(states[-1])
            self.assertTrue(torch.isfinite(logits).all())
            self.assertGreaterEqual(float(logits.min()), 0.0)

            # Causality check.
            other = self.x.clone()
            other[:, 10:] = (other[:, 10:] + 1) % len(data.VOCAB)
            torch.testing.assert_close(net(other)[:, :10], net(self.x)[:, :10], atol=0.0, rtol=0.0)

    def test_rolesplit_sharing_and_semi_constraints(self) -> None:
        for arm in ('t1b_nonneg_rolesplit', 't1b_signed_rolesplit_rms', 't1b_semi_rolesplit_rms',
                    't1b_signed_rolesplit_std', 't1b_semi_rolesplit_alibi'):
            net, meta = tb.build_arm(arm, 101)
            tb.verify_model_constraints(net, meta['strict'], meta['semi'])
            layer = net.layers[0]
            q_chunks = layer.q.chunk(4, dim=1)
            k_chunks = layer.k.chunk(4, dim=1)
            for h in (1, 3):
                torch.testing.assert_close(q_chunks[h], k_chunks[h], atol=0.0, rtol=0.0)
            for h in (0, 2):
                self.assertGreater(float((q_chunks[h] - k_chunks[h]).abs().max()), 1e-4)
            if not meta['strict']:
                _, traces = net.encode(self.x, capture_attn=True)
                for trace in traces:
                    a = trace[1]
                    for h in (1, 3):
                        diag = a[:, h].diagonal(dim1=-2, dim2=-1)[:, 1:]
                        self.assertEqual(float(diag.abs().max()), 0.0)
            other = self.x.clone()
            other[:, 9:] = (other[:, 9:] + 1) % len(data.VOCAB)
            torch.testing.assert_close(net(other)[:, :9], net(self.x)[:, :9], atol=1e-6, rtol=1e-6)

    def test_all_arms_build_and_forward(self) -> None:
        lengths = torch.tensor([12, 16, 20, 24])
        for arm in tb.ARMS:
            net, meta = tb.build_arm(arm, 101)
            logits, last = tb.forward_query(net, self.x, lengths)
            self.assertEqual(logits.shape, (4, len(data.VOCAB)))
            self.assertEqual(last.shape[0], 4)
            self.assertTrue(torch.isfinite(logits).all())
            # Ensure gradients flow cleanly.
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3]))
            loss.backward()
            tb.verify_model_constraints(net, meta['strict'], meta['semi'])

    def test_owner_cycle_changes_every_target_and_preserves_lengths(self) -> None:
        rows = data.heldout(3, mixed=True, split='val')['brief']
        cycled, middle_pos = tb.owner_cycle_prompts(rows)
        self.assertEqual(len(cycled), len(rows))
        self.assertEqual(len(cycled), 2700)
        self.assertEqual(sum(p == 1 for p in middle_pos), 900)
        dot = data.INDEX['.']
        for (x, y), (cx, cy) in zip(rows, cycled):
            self.assertEqual(len(x), len(cx))
            self.assertNotEqual(y, cy)
            # Every non-owner position is preserved.
            stops = [i for i, tok in enumerate(x) if tok == dot]
            owner_positions = {0, stops[0] + 1, stops[1] + 1}
            for idx, (a, b) in enumerate(zip(x, cx)):
                if idx not in owner_positions:
                    self.assertEqual(a, b)
            # Check tail query owner now points to cy.
            query = cx[-1]
            c_starts = [0, stops[0] + 1, stops[1] + 1]
            owners = [cx[s] for s in c_starts]
            nouns = [cx[e - 1] for e in stops]
            self.assertEqual(nouns[owners.index(query)], cy)


if __name__ == '__main__':
    unittest.main()
