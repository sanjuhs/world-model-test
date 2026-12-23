"""Unit tests for Track 2 architectures: strict nonnegativity, causality, Q/K tying, param audit, and AdamW steps."""
from __future__ import annotations

import unittest
import torch
from torch.nn import functional as F

from positive_lab import track2_architectures as t2


class Track2ArchitectureTests(unittest.TestCase):
    def test_all_arms_constraints_causality_and_steps(self) -> None:
        torch.manual_seed(17)
        x = torch.randint(0, 256, (3, 20))
        y = torch.randint(0, 256, (3, 20))
        print('\nTrack 2 parameter counts (vocab=2048, 6L, 4H):')
        for arm in t2.ARMS:
            net, meta = t2.build_arm(arm, 101, vocab=2048, length=128, layers=6)
            print(f"  {arm:24s}: {meta['parameters']:,} params (strict={meta['strict']}, semi={meta['semi']})")
            t2.assert_effective_nonneg(net)
            states, traces = net.encode(x, capture_attn=True)
            logits = net.logits(states[-1])
            self.assertEqual(logits.shape, (3, 20, 2048))
            self.assertTrue(torch.isfinite(logits).all())
            if meta['strict']:
                self.assertGreaterEqual(float(logits.detach().min()), 0.0)
                for trace in traces:
                    for tensor in trace:
                        self.assertTrue(torch.isfinite(tensor).all())
                        self.assertGreaterEqual(float(tensor.detach().min()), 0.0)
            # Strict-past check on odd heads (1, 3).
            for trace in traces:
                a = trace[1]
                for h in (1, 3):
                    diag = a[:, h].diagonal(dim1=-2, dim2=-1)[:, 1:]
                    self.assertEqual(float(diag.detach().abs().max()), 0.0)
            # Q/K tying check for divgate and dualrail_cp (softplus and PGD).
            if arm == 't2_nonneg_divgate':
                blk = net.layers[0]
                qc = blk.q.effective_weight().chunk(4, dim=1)
                kc = blk._k_weight().chunk(4, dim=1)
                for h in (1, 3):
                    torch.testing.assert_close(qc[h], kc[h], atol=0.0, rtol=0.0)
                for h in (0, 2):
                    self.assertGreater(float((qc[h] - kc[h]).detach().abs().max()), 1e-4)
            if arm == 't2_nonneg_divgate_pgd':
                blk = net.layers[0]
                qc = blk.q.detach().chunk(4, dim=1)
                kc = blk._k_weight().detach().chunk(4, dim=1)
                for h in (1, 3):
                    torch.testing.assert_close(qc[h], kc[h], atol=0.0, rtol=0.0)
                for h in (0, 2):
                    self.assertGreater(float((qc[h] - kc[h]).abs().max()), 1e-4)
            if arm == 't2_nonneg_dualrail_cp':
                blk = net.layers[0]
                qs, qc = blk.q.effective_weights()
                ks, kc = blk._k_weights()
                for h in (1, 3):
                    torch.testing.assert_close(qs.chunk(4, dim=1)[h], ks.chunk(4, dim=1)[h], atol=0.0, rtol=0.0)
                    torch.testing.assert_close(qc.chunk(4, dim=1)[h], kc.chunk(4, dim=1)[h], atol=0.0, rtol=0.0)
            if arm == 't2_nonneg_dualrail_cp_pgd':
                blk = net.layers[0]
                qs, qc = blk.qs.detach(), blk.qc.detach()
                ks, kc = blk._k_weights()
                ks, kc = ks.detach(), kc.detach()
                for h in (1, 3):
                    torch.testing.assert_close(qs.chunk(4, dim=1)[h], ks.chunk(4, dim=1)[h], atol=0.0, rtol=0.0)
                    torch.testing.assert_close(qc.chunk(4, dim=1)[h], kc.chunk(4, dim=1)[h], atol=0.0, rtol=0.0)
            if arm in ('t2_nonneg_dualrail_pgd', 't2_nonneg_dualrail_cp_pgd'):
                overlap = float((net.emb_p.detach() * net.emb_n.detach()).sum(-1).mean())
                self.assertLess(overlap, 0.05, f'{arm} dual-rail embedding overlap too high: {overlap}')

            # Causality check.
            other = x.clone()
            other[:, 10:] = (other[:, 10:] + 1) % 256
            torch.testing.assert_close(net(other)[:, :10], net(x)[:, :10], atol=1e-5, rtol=1e-5)

            # 2 AdamW steps stay finite and satisfy constraints.
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(x).reshape(-1, 2048), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                net.constrain()
                t2.assert_effective_nonneg(net)


if __name__ == '__main__':
    unittest.main()
