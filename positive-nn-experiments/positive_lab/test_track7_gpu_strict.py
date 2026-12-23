"""Unit tests for Track 7 scaled/sharpened strict, semi, and signed arms plus GPU portability."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from curriculum import corpus_v3 as c3
from . import gpu_utils
from . import track2_architectures as t2a
from . import track2_train as t2t
from . import track4_gating as t4g
from . import track4_scale_growth as t4c
from . import track4_steering as t4s

T7_ARMS = (
    't7_signed_w128_8L_grow_ls',
    't7_semi_w128_12L_grow_ls',
    't7_semi_w256_8L_grow_ls',
    't7_semi_w256_12L_grow_ls',
    't7_dualrail_cp_w64_8L_divwta_grow_ls',
    't7_dualrail_cp_w96_8L_divwta_grow_ls',
    't7_dualrail_cp_w96_8L_divwta32_grow_ls',
    't7_dualrail_cp_w128_8L_divwta_grow_ls',
    't7_dualrail_cp_w128_12L_divwta_grow_ls',
)


def _dummy_batch(count: int = 4) -> list[tuple[dict, list[int]]]:
    recs = []
    for i in range(count):
        ids = [5 + ((i * 7 + j) % 40) for j in range(18)]
        recs.append((dict(source='stories', answer_start_tok=12 if i % 2 == 0 else None), ids))
    return recs


class Track7GpuStrictTests(unittest.TestCase):
    def test_all_t7_arms_constraints_causality_and_mask_parity(self):
        print('\nTrack 7 parameter counts (vocab=2048):')
        x = torch.randint(0, 64, (2, 16))
        x_pert = x.clone()
        x_pert[:, 12:] = (x_pert[:, 12:] + 13) % 64

        for arm in T7_ARMS:
            net, meta = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
            net.eval()
            print(f'  {arm:38s}: {meta["parameters"]:>10,} params (strict={meta["strict"]}, L={meta["layers"]}, dim={meta["dim"]})')
            with torch.inference_mode():
                states, _ = t2t.encode_with_means(net, x)
                logits = net.logits(states[-1])
                self.assertTrue(torch.isfinite(logits).all(), arm)
                states_p, _ = t2t.encode_with_means(net, x_pert)
                logits_p = net.logits(states_p[-1])
                diff = float((logits[:, :12] - logits_p[:, :12]).abs().max())
                self.assertLess(diff, 1e-5, f'Causality leak on {arm}: {diff}')

                if meta['strict']:
                    t2a.assert_effective_nonneg(net)
                    self.assertGreaterEqual(float(states[-1].min()), 0.0, arm)
                    self.assertGreaterEqual(float(logits.min()), 0.0, arm)
                    self.assertEqual(meta['attn_scale'], 22.0)
                    self.assertEqual(meta['sim_eps'], 0.02)
                    self.assertEqual(meta['compete_eps'], 0.02)

                st_mask, _ = t4g.encode_with_mlp_mask(net, x, None)
                mdiff = float((states[-1] - st_mask[-1]).abs().max())
                self.assertLess(mdiff, 1e-5, f'Mask parity mismatch on {arm}: {mdiff}')

                v_rand = t4s._rms_norm_vec(net, torch.rand(states[-1].size(-1)).clamp_min(1e-6))
                steered = t4s.apply_positive_steering(net, states[-1][:, -1], v_rand, 1.0)
                if meta['strict']:
                    self.assertGreaterEqual(float(steered.min()), 0.0, arm)
                    self.assertGreaterEqual(float(net.logits(steered).min()), 0.0, arm)

    def test_12L_growth_layerskip_and_portable_checkpoint(self):
        batch = _dummy_batch(4)
        for arm in ('t7_semi_w128_12L_grow_ls', 't7_dualrail_cp_w64_8L_divwta_grow_ls'):
            net, meta = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            target_L = meta['layers']
            self.assertEqual(t4c._active_for_step(1, 100, True, target_L), 2)
            self.assertEqual(t4c._active_for_step(100, 100, True, target_L), target_L)
            if target_L == 12:
                self.assertEqual([t4c._active_for_step(s, 100, True, 12) for s in (14, 28, 44, 60, 76, 77)],
                                 [2, 4, 6, 8, 10, 12])
                self.assertEqual(len(t4c._exit_weights(12)), 6)
            active = 2
            for next_active in range(4, target_L + 1, 2):
                t4c.grow_layers_(net, active, next_active)
                active = next_active
                ll, lq = t4c.decoupled_layerskip_step(
                    net, opt, batch, active, True, smoothing=float(meta['smoothing']), qa_weight=2.0
                )
                self.assertTrue(torch.isfinite(torch.tensor([ll, lq])).all())
            if meta['strict']:
                t2a.assert_effective_nonneg(net)

            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / f'{arm}.pt'
                gpu_utils.save_checkpoint(ckpt, meta, net)
                loaded = torch.load(ckpt, map_location='cpu', weights_only=False)
                for k, v in loaded['weights'].items():
                    self.assertEqual(v.device.type, 'cpu', f'{arm}:{k}')

    def test_cuda_smoke_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA not available on this host')
        dev = gpu_utils.resolve_device('cuda')
        gpu_utils.configure_runtime(dev)
        batch = _dummy_batch(4)
        for arm in ('t7_dualrail_cp_w96_8L_divwta_grow_ls', 't7_signed_w128_8L_grow_ls'):
            net, meta = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
            net.to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002)
            ll, lq = t4c.decoupled_layerskip_step(
                net, opt, batch, active_layers=meta['layers'], use_layerskip=True,
                smoothing=float(meta['smoothing']), qa_weight=2.0,
            )
            self.assertTrue(torch.isfinite(torch.tensor([ll, lq])).all(), arm)
            bx, _ = t2t.collate_records(batch, device=dev)
            st_ref, _ = t2t.encode_with_means(net, bx)
            st_msk, _ = t4g.encode_with_mlp_mask(net, bx, None)
            self.assertLess(float((st_ref[-1] - st_msk[-1]).abs().max()), 1e-4, arm)
            if meta['strict']:
                t2a.assert_effective_nonneg(net)
                self.assertGreaterEqual(float(st_ref[-1].min()), 0.0, arm)
                self.assertGreaterEqual(float(net.logits(st_ref[-1]).min()), 0.0, arm)
            v_rand = t4s._rms_norm_vec(net, torch.rand(st_ref[-1].size(-1), device=dev).clamp_min(1e-6))
            steered = t4s.apply_positive_steering(net, st_ref[-1][:, -1], v_rand, 1.0)
            self.assertEqual(steered.device.type, 'cuda')
            if meta['strict']:
                self.assertGreaterEqual(float(steered.min()), 0.0)
            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / f'{arm}.pt'
                gpu_utils.save_checkpoint(ckpt, meta, net)
                loaded = torch.load(ckpt, map_location='cpu', weights_only=False)
                self.assertTrue(all(v.device.type == 'cpu' for v in loaded['weights'].values()))
                net2, _ = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
                net2.load_state_dict(loaded['weights'])
                self.assertEqual(gpu_utils.model_device(net2).type, 'cpu')


if __name__ == '__main__':
    unittest.main()
