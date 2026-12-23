"""Unit tests for Track 5 (sparse strict zero-sub DualRail) and Track 6 (w192, 8L, reasoning_boost)."""
from __future__ import annotations

from collections import Counter
import random
import unittest

import torch
from torch.nn import functional as F

from curriculum import corpus_v3 as c3
from positive_lab import track2_architectures as t2a
from positive_lab import track3_curriculum as t3
from positive_lab import track4_gating as t4g
from positive_lab import track4_scale_growth as t4c
from positive_lab import track4_steering as t4s


def _eff_units(h: torch.Tensor) -> float:
    p = h.reshape(-1, h.size(-1)).double().clamp_min(0.0)
    rs = p.sum(-1, keepdim=True)
    ok = rs.squeeze(-1) > 1e-9
    q = p[ok] / rs[ok]
    return float((-torch.xlogy(q, q).sum(-1)).exp().mean())


class Track5And6Tests(unittest.TestCase):
    def test_sparse_dualrail_constraints_sparsity_causality_and_steps(self) -> None:
        torch.manual_seed(71)
        x = torch.randint(0, 256, (3, 20))
        y = torch.randint(0, 256, (3, 20))

        dense_net, _ = t2a.build_arm('t2_nonneg_dualrail_cp_pgd', 101, vocab=2048, length=128, layers=6)
        dense_net.eval()
        with torch.inference_mode():
            _, dense_tr = dense_net.encode(x)
            dense_eff = _eff_units(dense_tr[-1][0])
        self.assertGreater(dense_eff, 120.0)

        for arm, eff_cap in (('t5_dualrail_cp_topk', 24.01), ('t5_dualrail_cp_divwta', 60.0)):
            net, meta = t2a.build_arm(arm, 101, vocab=2048, length=128, layers=6)
            self.assertTrue(meta['strict'])
            t2a.assert_effective_nonneg(net)
            states, traces = net.encode(x)
            logits = net.logits(states[-1])
            self.assertGreaterEqual(float(logits.detach().min()), 0.0)
            for tr in traces:
                for ten in tr:
                    self.assertTrue(torch.isfinite(ten).all())
                    self.assertGreaterEqual(float(ten.detach().min()), 0.0)

            eff = _eff_units(traces[-1][0].detach())
            print(f'  SPARSITY {arm:24s}: eff_units={eff:.2f} (dense={dense_eff:.2f}, cap={eff_cap})')
            self.assertLessEqual(eff, eff_cap)

            # Q/K tying on odd heads.
            blk = net.layers[0]
            ks, kc = blk._k_weights()
            for h in (1, 3):
                torch.testing.assert_close(blk.qs.detach().chunk(4, dim=1)[h], ks.detach().chunk(4, dim=1)[h], atol=0.0, rtol=0.0)
                torch.testing.assert_close(blk.qc.detach().chunk(4, dim=1)[h], kc.detach().chunk(4, dim=1)[h], atol=0.0, rtol=0.0)

            # Dual-rail embedding disjointness.
            overlap = float((net.emb_p.detach() * net.emb_n.detach()).sum(-1).mean())
            self.assertLess(overlap, 0.05)

            # Causality.
            other = x.clone()
            other[:, 10:] = (other[:, 10:] + 1) % 256
            torch.testing.assert_close(net(other)[:, :10], net(x)[:, :10], atol=1e-5, rtol=1e-5)

            # Finite AdamW steps preserve nonnegativity.
            opt = torch.optim.AdamW(net.parameters(), lr=0.003)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(x).reshape(-1, 2048), y.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                net.constrain()
                t2a.assert_effective_nonneg(net)

    def test_gating_mask_and_steering_on_track5_and_track6(self) -> None:
        torch.manual_seed(73)
        x = torch.randint(0, 256, (2, 16))
        specs = [
            ('t2', 't5_dualrail_cp_topk'),
            ('t2', 't5_dualrail_cp_divwta'),
            ('t4c', 't6_semi_w192_grow_ls'),
            ('t4c', 't6_semi_w128_8L_grow_ls'),
            ('t4c', 't6_dualrail_cp_w64_topk_grow_ls'),
        ]
        for mod_k, arm in specs:
            net, meta = t2a.build_arm(arm, 101, vocab=2048, length=128, layers=6) if mod_k == 't2' else t4c.build_scale_arm(arm, 101)
            net.eval()
            with torch.inference_mode():
                st_ref, _ = net.encode(x)
                st_none, hs = t4g.encode_with_mlp_mask(net, x, None)
                torch.testing.assert_close(st_ref[-1], st_none[-1], atol=1e-5, rtol=1e-5)
                ones = [torch.ones(h.size(-1)) for h in hs]
                st_ones, _ = t4g.encode_with_mlp_mask(net, x, ones)
                torch.testing.assert_close(st_ref[-1], st_ones[-1], atol=1e-5, rtol=1e-5)
                # Zeroing all units in layer 0 changes output and preserves strict nonnegativity.
                abl = [torch.ones(h.size(-1)) for h in hs]
                abl[0].zero_()
                st_abl, _ = t4g.encode_with_mlp_mask(net, x, abl)
                self.assertGreater(float((st_ref[-1] - st_abl[-1]).abs().max()), 1e-4, arm)
                if meta['strict']:
                    self.assertGreaterEqual(float(st_abl[-1].min()), 0.0)
                    self.assertGreaterEqual(float(net.logits(st_abl[-1]).min()), 0.0)

                last = st_ref[-1][:, -1]
                v = torch.rand(last.size(-1)).clamp_min(1e-6)
                v = v / v.norm()
                steered = t4s.apply_positive_steering(net, last, v, 1.5)
                self.assertGreater(float((steered - last).abs().max()), 1e-3)
                if meta['strict']:
                    self.assertGreaterEqual(float(steered.min()), 0.0)
                    self.assertGreaterEqual(float(net.logits(steered).min()), 0.0)

    def test_track6_8L_and_w192_growth_and_layerskip_steps(self) -> None:
        torch.manual_seed(79)
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        train_recs = c3.load_stage_records('train', (1,))[:200]
        batch = [(r, ids) for r, ids in train_recs if r['prompt']][:8] + [(r, ids) for r, ids in train_recs if not r['prompt']][:4]

        for arm, transitions in (
            ('t6_semi_w192_grow_ls', ((2, 4), (4, 6))),
            ('t6_semi_w128_8L_grow_ls', ((2, 4), (4, 6), (6, 8))),
        ):
            net, meta = t4c.build_scale_arm(arm, 101)
            L = int(meta['layers'])
            scales = [1.0] * L
            for old_n, new_n in transitions:
                with torch.inference_mode():
                    pre = float(F.cross_entropy(net.logits(t4c.encode_partial(net, x, old_n, scales)[-1]).reshape(-1, c3.VOCAB), y.reshape(-1)))
                    t4c.grow_layers_(net, old_n, new_n)
                    for idx_g in range(old_n, new_n):
                        scales[idx_g] = 0.08
                    post = float(F.cross_entropy(net.logits(t4c.encode_partial(net, x, new_n, scales)[-1]).reshape(-1, c3.VOCAB), y.reshape(-1)))
                self.assertLess(abs(post - pre), 1.5, f'{arm} {old_n}->{new_n}: {pre:.3f}->{post:.3f}')
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            ll, lq = t4c.decoupled_layerskip_step(net, opt, batch, L, True, smoothing=meta['smoothing'], layer_scales=scales)
            self.assertTrue(torch.isfinite(torch.tensor(ll)))
            self.assertTrue(torch.isfinite(torch.tensor(lq)))
            t2a.assert_effective_nonneg(net)

    def test_reasoning_boost_batch_composition_and_zero_val_overlap(self) -> None:
        train_recs = c3.load_stage_records('train', (1, 2, 3, 4))
        val_recs = c3.load_stage_records('val', (1, 2, 3, 4))
        val_prompts = {' '.join(r['prompt'].lower().split()) for r, _ in val_recs if r['prompt']}
        pool = t3.CorpusV3FamilyPool(train_recs)
        rng = random.Random(123)
        for step in (1, 2):
            batch = pool.sample_paired_batch((0.15, 0.15, 0.25, 0.45), step, rng, batch_mode='reasoning_boost')
            self.assertEqual(len(batch), 48)
            counts = Counter(r['source'] for r, _ in batch)
            self.assertEqual(counts['stories'], 5)
            self.assertEqual(counts['domain_drone'], 4)
            self.assertEqual(counts['domain_culinary'] + counts['domain_astronomy'], 3)
            self.assertEqual(counts['binding'], 20)
            self.assertEqual(counts['belief'], 8)
            self.assertEqual(counts['cognitive_core'], 2)
            self.assertEqual(counts['math_skills'], 6)
            for src, fam_sz in (('binding', 4), ('belief', 4), ('cognitive_core', 2)):
                fams = Counter(r['family_id'] for r, _ in batch if r['source'] == src)
                self.assertTrue(all(v == fam_sz for v in fams.values()), f'Incomplete {src}: {fams}')
            for r, _ in batch:
                if r['prompt']:
                    self.assertNotIn(' '.join(r['prompt'].lower().split()), val_prompts)


if __name__ == '__main__':
    unittest.main()
