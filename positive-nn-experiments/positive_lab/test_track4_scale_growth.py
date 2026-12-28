"""Unit tests for Track 4C encode_partial, near-function-preserving grow_layers_, and decoupled LayerSkip steps."""
from __future__ import annotations

import random
import unittest
import torch
from torch.nn import functional as F

from curriculum import corpus_v3 as c3
from positive_lab import track2_architectures as t2a
from positive_lab import track2_train as t2t
from positive_lab import track3_curriculum as t3
from positive_lab import track4_scale_growth as t4c


class Track4ScaleGrowthTests(unittest.TestCase):
    def test_encode_partial_and_growth_transitions(self) -> None:
        torch.manual_seed(55)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        print('\nTrack 4C parameter counts (vocab=2048, 6L, 4H):')
        for arm in t4c.ARMS:
            net, meta = t4c.build_scale_arm(arm, 101)
            print(f"  {arm:28s}: {meta['parameters']:,} params (strict={meta['strict']}, grow_ls={meta['grow_ls']})")
            net.eval()
            with torch.inference_mode():
                st_full, _ = net.encode(x)
                L = int(meta['layers'])
                st_part = t4c.encode_partial(net, x, L)
                torch.testing.assert_close(st_full[-1], st_part[-1], atol=1e-5, rtol=1e-5)

            if meta['grow_ls']:
                L = int(meta['layers'])
                for old_n, new_n in tuple((k, k + 2) for k in range(2, L, 2)):
                    # Earlier layers have finished their warmup by the next growth event.
                    scales = [1.0] * L
                    with torch.inference_mode():
                        pre = float(F.cross_entropy(net.logits(t4c.encode_partial(net, x, old_n, scales)[-1]).reshape(-1, c3.VOCAB), y.reshape(-1)))
                        t4c.grow_layers_(net, old_n, new_n)
                        # CleanRail ramps residuals externally, while DualRail resets its gates.
                        if not meta['strict'] or isinstance(net, t2a.PGDCleanRailLM):
                            for idx_g in range(old_n, new_n):
                                scales[idx_g] = 0.08
                        t2a.assert_effective_nonneg(net)
                        post = float(F.cross_entropy(net.logits(t4c.encode_partial(net, x, new_n, scales)[-1]).reshape(-1, c3.VOCAB), y.reshape(-1)))
                    print(f'    growth {old_n}->{new_n}: {pre:.3f} -> {post:.3f}')
                    self.assertTrue(torch.isfinite(torch.tensor(post)))
                    self.assertLess(abs(post - pre), 1.5, f'{arm} {old_n}->{new_n} jumped {pre:.3f}->{post:.3f}')

    def test_decoupled_layerskip_steps_across_depths(self) -> None:
        train_recs = c3.load_stage_records('train', (1,))[:200]
        # Build minimal fake batch with both prose and QA tokens.
        qa_recs = [(r, ids) for r, ids in train_recs if r['prompt']][:8]
        prose_recs = [(r, ids) for r, ids in train_recs if not r['prompt']][:4]
        batch = qa_recs + prose_recs
        for arm in ('t4_semi_w128_grow_ls', 't4_dualrail_cp_w64_grow_ls'):
            net, meta = t4c.build_scale_arm(arm, 101)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            for active in (2, 4, 6):
                for _ in range(2):
                    ll, lq = t4c.decoupled_layerskip_step(net, opt, batch, active, True, smoothing=meta['smoothing'])
                    self.assertTrue(torch.isfinite(torch.tensor(ll)))
                    self.assertTrue(torch.isfinite(torch.tensor(lq)))
                t2a.assert_effective_nonneg(net)


if __name__ == '__main__':
    unittest.main()
