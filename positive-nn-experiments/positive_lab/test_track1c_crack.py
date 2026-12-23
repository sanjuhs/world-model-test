"""Unit tests for Track 1C-v2 tied-embedding models, constraints, masking, causality, and decoupled step."""
from __future__ import annotations

import unittest
import torch

from curriculum import padded_speakers as ps
from positive_lab import track1c_crack as tc2
from positive_lab.track1_binding import verify_model_constraints


class Track1CCrackTests(unittest.TestCase):
    def test_weight_tying_and_constraints(self) -> None:
        x = torch.randint(0, len(ps.VOCAB), (3, 22))
        for arm in tc2.ARMS:
            net, meta = tc2.build_arm(arm, 101)
            verify_model_constraints(net, meta['strict'], meta['semi'])
            if meta['tied_emb']:
                self.assertFalse(hasattr(net, 'read'))
            else:
                self.assertTrue(hasattr(net, 'read'))
            states, traces = net.encode(x, capture_attn=True)
            logits = net.logits(states[-1])
            self.assertEqual(logits.shape, (3, 22, len(ps.VOCAB)))
            self.assertTrue(torch.isfinite(logits).all())
            if meta['strict']:
                self.assertGreaterEqual(float(logits.detach().min()), 0.0)
                for trace in traces:
                    for t in trace:
                        self.assertGreaterEqual(float(t.detach().min()), 0.0)
            for trace in traces:
                a = trace[1]
                for h in (1, 3):
                    diag = a[:, h].diagonal(dim1=-2, dim2=-1)[:, 1:]
                    self.assertEqual(float(diag.abs().max()), 0.0)
            # Causality check.
            other = x.clone()
            other[:, 11:] = (other[:, 11:] + 1) % len(ps.VOCAB)
            torch.testing.assert_close(net(other)[:, :11], net(x)[:, :11], atol=1e-6, rtol=1e-6)

    def test_decoupled_step_preserves_constraints_and_finiteness(self) -> None:
        ds = ps.build_dataset(ps.SEED)
        qa_items = [r for g in ds['train_groups'][:2] for r in g]
        prose_items = ds['prose_seqs'][:2]
        for arm in tc2.ARMS:
            net, meta = tc2.build_arm(arm, 101)
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            lp, lq, _, _ = tc2.decoupled_step(net, opt, qa_items, prose_items, smoothing=meta['smoothing'])
            self.assertTrue(torch.isfinite(torch.tensor([lp, lq])).all())
            verify_model_constraints(net, meta['strict'], meta['semi'])


if __name__ == '__main__':
    unittest.main()
