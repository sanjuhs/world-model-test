"""Unit tests for Track 7 scaled/sharpened strict, semi, and signed arms plus GPU portability."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
import tempfile
import textwrap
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
    't8_signed_w256_8L_grow_ls',
    't8_signed_w256_12L_grow_ls',
)

T8_ARMS = (
    't8_dualrail_exp_w96_8L_divwta32_grow_ls',
    't8_dualrail_exp_w128_8L_divwta_grow_ls',
    't8_dualrail_exp_w128_12L_divwta_grow_ls',
)

T9_ARMS = (
    't9_cleanrail_unipolar_w128_8L_grow_ls',
    't9_cleanrail_bipolar_w128_8L_grow_ls',
    't9_cleanrail_unipolar_w128_12L_grow_ls',
    't9_cleanrail_unipolar_w192_8L_grow_ls',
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

    def test_exp_ratio_equivalence_and_t8_strict_invariants(self):
        # Exact mathematical equivalence to signed cosine ALiBi softmax attention.
        torch.manual_seed(777)
        b, h, t, hd = 2, 4, 16, 8
        qp, qn = t2a._joint_unit(torch.rand(b, h, t, hd), torch.rand(b, h, t, hd))
        kp, kn = t2a._joint_unit(torch.rand(b, h, t, hd), torch.rand(b, h, t, hd))
        prior = t2a.positive_prior(t, h, (1, 3))
        agree = qp @ kp.transpose(-2, -1) + qn @ kn.transpose(-2, -1)
        oppose = qp @ kn.transpose(-2, -1) + qn @ kp.transpose(-2, -1)
        a_pos = ((14.0 * agree).exp() / (14.0 * oppose).exp()) * prior[:, :t, :t]
        a_pos = a_pos / a_pos.sum(-1, keepdim=True).clamp_min(1e-30)
        q_s, k_s = qp - qn, kp - kn
        log_prior = torch.where(prior > 0, prior.clamp_min(1e-30).log(), torch.full_like(prior, float('-inf')))
        a_ref = torch.nn.functional.softmax(14.0 * (q_s @ k_s.transpose(-2, -1)) + log_prior[:, :t, :t], dim=-1)
        self.assertLess(float((a_pos - a_ref).abs().max()), 1e-5)
        self.assertGreaterEqual(float(a_pos.min()), 0.0)

        print('\nTrack 8 parameter counts (vocab=2048):')
        x = torch.randint(0, 64, (2, 16))
        x_pert = x.clone()
        x_pert[:, 12:] = (x_pert[:, 12:] + 13) % 64
        batch = _dummy_batch(4)
        for arm in T8_ARMS:
            net, meta = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
            net.eval()
            print(f'  {arm:42s}: {meta["parameters"]:>10,} params (attn_mode={meta["attn_mode"]}, L={meta["layers"]})')
            self.assertEqual(meta['attn_mode'], 'exp_ratio')
            self.assertEqual(meta['smoothing'], 0.01)
            self.assertEqual(meta['attn_scale'], 14.0)
            with torch.inference_mode():
                states, _ = t2t.encode_with_means(net, x)
                logits = net.logits(states[-1])
                self.assertTrue(torch.isfinite(logits).all(), arm)
                states_p, _ = t2t.encode_with_means(net, x_pert)
                logits_p = net.logits(states_p[-1])
                self.assertLess(float((logits[:, :12] - logits_p[:, :12]).abs().max()), 1e-5, arm)
                t2a.assert_effective_nonneg(net)
                self.assertGreaterEqual(float(states[-1].min()), 0.0, arm)
                self.assertGreaterEqual(float(logits.min()), 0.0, arm)
                st_mask, _ = t4g.encode_with_mlp_mask(net, x, None)
                self.assertLess(float((states[-1] - st_mask[-1]).abs().max()), 1e-5, arm)
                v_rand = t4s._rms_norm_vec(net, torch.rand(states[-1].size(-1)).clamp_min(1e-6))
                steered = t4s.apply_positive_steering(net, states[-1][:, -1], v_rand, 1.0)
                self.assertGreaterEqual(float(steered.min()), 0.0, arm)
                self.assertGreaterEqual(float(net.logits(steered).min()), 0.0, arm)

            if arm == 't8_dualrail_exp_w96_8L_divwta32_grow_ls':
                net.train()
                opt = torch.optim.AdamW(net.parameters(), lr=0.002)
                active = 2
                for next_active in (4, 6, 8):
                    t4c.grow_layers_(net, active, next_active)
                    active = next_active
                    ll, lq = t4c.decoupled_layerskip_step(
                        net, opt, batch, active, True, smoothing=float(meta['smoothing']), qa_weight=2.0
                    )
                    self.assertTrue(torch.isfinite(torch.tensor([ll, lq])).all(), arm)
                t2a.assert_effective_nonneg(net)
                with tempfile.TemporaryDirectory() as td:
                    ckpt = Path(td) / f'{arm}.pt'
                    gpu_utils.save_checkpoint(ckpt, meta, net)
                    loaded = torch.load(ckpt, map_location='cpu', weights_only=False)
                    self.assertTrue(all(v.device.type == 'cpu' for v in loaded['weights'].values()))

    def test_t9_cleanrail_ast_audit_and_strict_invariants(self):
        # AST audit: zero subtraction (ast.Sub), unary minus ONLY on integer literals, zero log calls.
        forbidden_calls = {'log', 'log1p', 'log_softmax', 'log2', 'log10'}
        for obj in (t2a._boltz_cmr, t2a.PGDCleanRailBlock, t2a.PGDCleanRailLM):
            src = textwrap.dedent(inspect.getsource(obj))
            tree = ast.parse(src)
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.Sub, f'Forbidden Sub in {obj.__name__}: line {getattr(node, "lineno", "?")}')
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                    self.assertIsInstance(
                        node.operand, ast.Constant,
                        f'Forbidden non-constant USub in {obj.__name__}: line {getattr(node, "lineno", "?")}',
                    )
                    self.assertIs(type(node.operand.value), int, f'Non-int USub in {obj.__name__}')
                if isinstance(node, ast.Call):
                    fn_name = None
                    if isinstance(node.func, ast.Attribute):
                        fn_name = node.func.attr
                    elif isinstance(node.func, ast.Name):
                        fn_name = node.func.id
                    self.assertNotIn(fn_name, forbidden_calls, f'Forbidden {fn_name} call in {obj.__name__}')

        print('\nTrack 9 parameter counts (vocab=2048):')
        x = torch.randint(0, 64, (2, 16))
        x_pert = x.clone()
        x_pert[:, 12:] = (x_pert[:, 12:] + 13) % 64
        batch = _dummy_batch(4)
        for arm in T9_ARMS:
            net, meta = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
            net.eval()
            print(f'  {arm:42s}: {meta["parameters"]:>10,} params (mlp_mode={meta["mlp_mode"]}, L={meta["layers"]})')
            self.assertTrue(meta['strict'])
            self.assertEqual(meta['smoothing'], 0.01)
            with torch.inference_mode():
                states, traces = t2t.encode_with_means(net, x)
                logits = net.logits(states[-1])
                self.assertTrue(torch.isfinite(logits).all(), arm)
                t2a.assert_effective_nonneg(net)
                for st, tr in zip(states, traces):
                    h, a = tr[0], tr[1]
                    self.assertGreaterEqual(float(st.min()), 0.0, arm)
                    self.assertGreaterEqual(float(h.min()), 0.0, arm)
                    self.assertGreaterEqual(float(a.min()), 0.0, arm)
                    self.assertLess(float((a.sum(-1) - 1.0).abs().max()), 1e-4, arm)
                self.assertGreaterEqual(float(logits.min()), 0.0, arm)

                states_p, _ = t2t.encode_with_means(net, x_pert)
                logits_p = net.logits(states_p[-1])
                self.assertLess(float((logits[:, :12] - logits_p[:, :12]).abs().max()), 1e-5, arm)

                st_mask, hs_mask = t4g.encode_with_mlp_mask(net, x, None)
                self.assertLess(float((states[-1] - st_mask[-1]).abs().max()), 1e-5, arm)
                # Verify explicit neuron mask alters output state (hs records pre-mask h, matching track4_gating convention).
                widths = [h.size(-1) for h in hs_mask]
                masks = t4g.build_masks([(0, 0), (1, 3)], widths)
                st_zero, hs_zero = t4g.encode_with_mlp_mask(net, x, masks)
                self.assertGreater(float((st_zero[0] - st_mask[0]).abs().max()), 1e-6, arm)
                self.assertGreaterEqual(float(hs_zero[0].min()), 0.0, arm)
                zero_l0 = [torch.zeros(widths[0])] + [torch.ones(w) for w in widths[1:]]
                st_no_mlp, _ = t4g.encode_with_mlp_mask(net, x, zero_l0)
                xp0, xn0 = t2a._joint_rms(net.emb_p[x], net.emb_n[x])
                _, _, tr0 = net.layers[0](xp0, xn0, net.prior)
                up0, un0 = tr0[4][..., :net.d_rail], tr0[4][..., net.d_rail:]
                exp_p, exp_n = t2a._joint_rms(*t2a._boltz_cmr(up0, un0, net.cmr_gamma))
                exp0 = torch.cat([exp_p, exp_n], -1)
                self.assertLess(float((st_no_mlp[0] - exp0).abs().max()), 1e-5, arm)

                v_rand = t4s._rms_norm_vec(net, torch.rand(states[-1].size(-1)).clamp_min(1e-6))
                steered = t4s.apply_positive_steering(net, states[-1][:, -1], v_rand, 1.0)
                self.assertGreaterEqual(float(steered.min()), 0.0, arm)
                self.assertGreaterEqual(float(net.logits(steered).min()), 0.0, arm)

            if arm in ('t9_cleanrail_unipolar_w128_8L_grow_ls', 't9_cleanrail_bipolar_w128_8L_grow_ls'):
                net.train()
                opt = torch.optim.AdamW(net.parameters(), lr=0.002)
                t4c.grow_layers_(net, 2, 4)
                lscales = [1.0, 1.0, 0.08, 0.08] + [1.0] * (meta['layers'] - 4)
                for step_i in range(3):
                    ll, lq = t4c.decoupled_layerskip_step(
                        net, opt, batch, 4, True, smoothing=float(meta['smoothing']),
                        qa_weight=2.0, layer_scales=lscales,
                    )
                    self.assertTrue(torch.isfinite(torch.tensor([ll, lq])).all(), f'{arm} step {step_i}')
                    for idx_g in (2, 3):
                        lscales[idx_g] = 0.08 + 0.92 * ((step_i + 1) / 3.0)
                t2a.assert_effective_nonneg(net)

    def test_cuda_smoke_if_available(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA not available on this host')
        dev = gpu_utils.resolve_device('cuda')
        gpu_utils.configure_runtime(dev)
        batch = _dummy_batch(4)
        for arm in (
            't7_dualrail_cp_w96_8L_divwta_grow_ls',
            't7_signed_w128_8L_grow_ls',
            't8_dualrail_exp_w96_8L_divwta32_grow_ls',
            *T9_ARMS,
        ):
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
            self.assertLess(float((st_ref[-1] - st_msk[-1]).detach().abs().max()), 1e-4, arm)
            if meta['strict']:
                t2a.assert_effective_nonneg(net)
                self.assertGreaterEqual(float(st_ref[-1].detach().min()), 0.0, arm)
                self.assertGreaterEqual(float(net.logits(st_ref[-1]).detach().min()), 0.0, arm)
            v_rand = t4s._rms_norm_vec(net, torch.rand(st_ref[-1].size(-1), device=dev).clamp_min(1e-6))
            steered = t4s.apply_positive_steering(net, st_ref[-1][:, -1], v_rand, 1.0)
            self.assertEqual(steered.device.type, 'cuda')
            if meta['strict']:
                self.assertGreaterEqual(float(steered.detach().min()), 0.0)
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
