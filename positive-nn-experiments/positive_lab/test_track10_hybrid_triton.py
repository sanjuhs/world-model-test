"""Track 10 tests: Hybrid & Sparse-Bipolar CleanRail + fused zero-sub Triton kernels."""
from __future__ import annotations

import ast
import inspect
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from curriculum import corpus_v3 as c3
from . import cleanrail_kernels as ck
from . import gpu_utils
from . import track1_binding as t1b
from . import track2_architectures as t2a
from . import track2_train as t2t
from . import track4_gating as t4g
from . import track4_scale_growth as t4c
from . import track4_steering as t4s

T10_ARMS = (
    't10_cleanrail_hybrid_w128_8L_grow_ls',
    't10_cleanrail_hybrid_w192_8L_grow_ls',
    't10_cleanrail_hybrid_w128_12L_grow_ls',
    't10_cleanrail_sbipolar_w192_8L_grow_ls',
    't10_cleanrail_sbipolar_w128_12L_grow_ls',
    't10_cleanrail_sbipolar_w192_12L_grow_ls',
)


def _dummy_batch(n: int = 4, seq: int = 16) -> list[tuple[dict, list[int]]]:
    out = []
    for i in range(n):
        ids = [(i * 7 + j * 3) % 64 for j in range(seq)]
        rec = dict(
            source='domain_drone' if i % 2 == 0 else 'binding',
            prompt=(i % 2 == 1),
            answer_start_tok=8,
            family_id=f'fam_{i // 2}',
            role='truth',
        )
        out.append((rec, ids))
    return out


def _audit_zero_sub_zero_log(testcase: unittest.TestCase, obj, name: str) -> None:
    forbidden_calls = {'log', 'log1p', 'log_softmax', 'log2', 'log10'}
    target = getattr(obj, 'fn', obj)
    src = textwrap.dedent(inspect.getsource(target))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        testcase.assertNotIsInstance(node, ast.Sub, f'Forbidden Sub in {name}: line {getattr(node, "lineno", "?")}')
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            testcase.assertIsInstance(
                node.operand, ast.Constant,
                f'Forbidden non-constant USub in {name}: line {getattr(node, "lineno", "?")}',
            )
            testcase.assertIs(type(node.operand.value), int, f'Non-int USub in {name}')
        if isinstance(node, ast.Call):
            fn_name = None
            if isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn_name = node.func.id
            testcase.assertNotIn(fn_name, forbidden_calls, f'Forbidden {fn_name} call in {name}')


def _set_use_triton(net: t2a.PGDCleanRailLM, flag: bool) -> None:
    net.use_triton = flag
    for layer in net.layers:
        layer.use_triton = flag


class Track10HybridTritonTests(unittest.TestCase):
    def test_ast_zero_sub_zero_log_modules_and_triton_fwd_kernels(self):
        for obj in (t2a._boltz_cmr, t2a._sparse_dual_weight, t2a.PGDCleanRailBlock, t2a.PGDCleanRailLM):
            _audit_zero_sub_zero_log(self, obj, obj.__name__)
        if ck.HAS_TRITON:
            for k in (ck._boltz_cmr_fwd_kernel, ck._boltz_mlp_fwd_kernel, ck._exp_ratio_attn_fwd_kernel):
                _audit_zero_sub_zero_log(self, k, getattr(getattr(k, 'fn', k), '__name__', repr(k)))

    def test_all_t10_arms_strict_invariants_and_cross_mode_growth(self):
        print('\nTrack 10 parameter counts (vocab=2048):')
        x = torch.randint(0, 64, (2, 16))
        x_pert = x.clone()
        x_pert[:, 12:] = (x_pert[:, 12:] + 13) % 64
        batch = _dummy_batch(4)
        for arm in T10_ARMS:
            net, meta = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
            net.eval()
            print(f'  {arm:42s}: {meta["parameters"]:>10,} params (mlp_mode={meta["mlp_mode"]}, L={meta["layers"]})')
            self.assertTrue(meta['strict'])
            self.assertEqual(meta['smoothing'], 0.01)
            if 'hybrid' in arm:
                half = meta['layers'] // 2
                self.assertEqual(net.mlp_modes, ('unipolar',) * half + ('sparse_bipolar',) * half)
            else:
                self.assertTrue(all(m == 'sparse_bipolar' for m in net.mlp_modes))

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
                widths = [h.size(-1) for h in hs_mask]
                masks = t4g.build_masks([(0, 0), (1, 3)], widths)
                st_zero, _ = t4g.encode_with_mlp_mask(net, x, masks)
                self.assertGreater(float((st_zero[0] - st_mask[0]).abs().max()), 1e-6, arm)

                v_rand = t4s._rms_norm_vec(net, torch.rand(states[-1].size(-1)).clamp_min(1e-6))
                steered = t4s.apply_positive_steering(net, states[-1][:, -1], v_rand, 1.0)
                self.assertGreaterEqual(float(steered.min()), 0.0, arm)
                self.assertGreaterEqual(float(net.logits(steered).min()), 0.0, arm)

        # Cross-mode growth 2L -> 4L -> 6L on hybrid_w128_8L (L0-L3 unipolar, L4-L5 sparse_bipolar).
        net_h, meta_h = t4c.build_scale_arm('t10_cleanrail_hybrid_w128_8L_grow_ls', seed=101,
                                            vocab=c3.VOCAB, length=c3.MAX_SEQ)
        opt = torch.optim.AdamW(net_h.parameters(), lr=0.002)
        bx, by = t2t.collate_records(batch)
        valid = by != -100
        lscales = [1.0] * 8

        t4c.grow_layers_(net_h, 2, 4)
        lscales[2] = lscales[3] = 0.08
        for _ in range(2):
            ll, lq = t4c.decoupled_layerskip_step(net_h, opt, batch, 4, True, smoothing=0.01,
                                                  qa_weight=2.0, layer_scales=lscales)
            self.assertTrue(torch.isfinite(torch.tensor([ll, lq])).all())
        lscales[2] = lscales[3] = 1.0

        with torch.inference_mode():
            pre_ce = float(F.cross_entropy(net_h.logits(t4c.encode_partial(net_h, bx, 4, lscales)[-1][valid]),
                                           by[valid], label_smoothing=0.01))
            t4c.grow_layers_(net_h, 4, 6)
            lscales[4] = lscales[5] = 0.08
            post_ce = float(F.cross_entropy(net_h.logits(t4c.encode_partial(net_h, bx, 6, lscales)[-1][valid]),
                                            by[valid], label_smoothing=0.01))
        print(f'  Cross-mode growth 4L(uni)->6L(uni+sbip): pre_ce={pre_ce:.4f} post_ce={post_ce:.4f} diff={post_ce - pre_ce:+.4f}')
        self.assertLess(abs(post_ce - pre_ce), 0.25)
        for step_i in range(3):
            ll, lq = t4c.decoupled_layerskip_step(net_h, opt, batch, 6, True, smoothing=0.01,
                                                  qa_weight=2.0, layer_scales=lscales)
            self.assertTrue(torch.isfinite(torch.tensor([ll, lq])).all(), f'hybrid step {step_i}')
            for idx_g in (4, 5):
                lscales[idx_g] = 0.08 + 0.92 * ((step_i + 1) / 3.0)
        for idx_sb in range(4, 8):
            self.assertGreaterEqual(float(net_h.layers[idx_sb].b_inh.detach().min()), 0.25 - 1e-6)
        t2a.assert_effective_nonneg(net_h)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'hybrid.pt'
            gpu_utils.save_checkpoint(ckpt, meta_h, net_h)
            loaded = torch.load(ckpt, map_location='cpu', weights_only=False)
            net_h2, _ = t4c.build_scale_arm('t10_cleanrail_hybrid_w128_8L_grow_ls', seed=101,
                                            vocab=c3.VOCAB, length=c3.MAX_SEQ)
            net_h2.load_state_dict(loaded['weights'])
            self.assertEqual(net_h2.mlp_modes, net_h.mlp_modes)

    def test_cuda_triton_parity_and_speedup(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA not available on this host')
        self.assertTrue(ck.HAS_TRITON, 'Triton must be installed on CUDA host')
        dev = gpu_utils.resolve_device('cuda')
        gpu_utils.configure_runtime(dev)
        torch.manual_seed(123)

        # 1. boltz_cmr_op & boltz_mlp_act_op parity across widths (128, 192, 512, 768).
        for d in (128, 192, 512, 768):
            p0 = torch.rand(4, 16, d, device=dev) * 2.0
            n0 = torch.rand(4, 16, d, device=dev) * 2.0
            p_ref, n_ref = p0.clone().requires_grad_(True), n0.clone().requires_grad_(True)
            p_tri, n_tri = p0.clone().requires_grad_(True), n0.clone().requires_grad_(True)
            yp_r, yn_r = ck.boltz_cmr_op(p_ref, n_ref, gamma=4.0, cap=8.0, use_triton=False)
            yp_t, yn_t = ck.boltz_cmr_op(p_tri, n_tri, gamma=4.0, cap=8.0, use_triton=True)
            self.assertLess(float((yp_r - yp_t).abs().max()), 1e-4, f'cmr yp d={d}')
            self.assertLess(float((yn_r - yn_t).abs().max()), 1e-4, f'cmr yn d={d}')
            gy_p = torch.randn_like(yp_r)
            gy_n = torch.randn_like(yn_r)
            (yp_r * gy_p + yn_r * gy_n).sum().backward()
            (yp_t * gy_p + yn_t * gy_n).sum().backward()
            self.assertLess(float((p_ref.grad - p_tri.grad).abs().max()), 5e-4, f'cmr gp d={d}')
            self.assertLess(float((n_ref.grad - n_tri.grad).abs().max()), 5e-4, f'cmr gn d={d}')

            b0 = torch.rand(d, device=dev) * 0.6 + 0.1
            ze_r, zi_r, b_r = p0.clone().requires_grad_(True), n0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
            ze_t, zi_t, b_t = p0.clone().requires_grad_(True), n0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
            h_r = ck.boltz_mlp_act_op(ze_r, zi_r, b_r, gamma=7.5, cap=8.0, use_triton=False)
            h_t = ck.boltz_mlp_act_op(ze_t, zi_t, b_t, gamma=7.5, cap=8.0, use_triton=True)
            self.assertLess(float((h_r - h_t).abs().max()), 1e-4, f'mlp h d={d}')
            gh = torch.randn_like(h_r)
            (h_r * gh).sum().backward()
            (h_t * gh).sum().backward()
            self.assertLess(float((ze_r.grad - ze_t.grad).abs().max()), 5e-4, f'mlp gze d={d}')
            self.assertLess(float((zi_r.grad - zi_t.grad).abs().max()), 5e-4, f'mlp gzi d={d}')
            self.assertLess(float((b_r.grad - b_t.grad).abs().max()), 5e-4, f'mlp gb d={d}')

        # 2. exp_ratio_attn_op parity across T in (1, 17, 128).
        prior_full = t1b.positive_prior(128, 6, (1, 3, 5)).to(dev)
        for t in (1, 17, 128):
            ag0 = torch.rand(3, 6, t, t, device=dev) * 0.8
            op0 = torch.rand(3, 6, t, t, device=dev) * 0.8
            ag_r, op_r = ag0.clone().requires_grad_(True), op0.clone().requires_grad_(True)
            ag_t, op_t = ag0.clone().requires_grad_(True), op0.clone().requires_grad_(True)
            a_r = ck.exp_ratio_attn_op(ag_r, op_r, prior_full[:, :t, :t], scale=12.0, use_triton=False)
            a_t = ck.exp_ratio_attn_op(ag_t, op_t, prior_full[:, :t, :t], scale=12.0, use_triton=True)
            self.assertLess(float((a_r - a_t).abs().max()), 1e-4, f'attn fwd t={t}')
            ga = torch.randn_like(a_r)
            (a_r * ga).sum().backward()
            (a_t * ga).sum().backward()
            self.assertLess(float((ag_r.grad - ag_t.grad).abs().max()), 5e-4, f'attn gag t={t}')
            self.assertLess(float((op_r.grad - op_t.grad).abs().max()), 5e-4, f'attn gop t={t}')

        # 3. Full model forward + backward gradient parity (exact FP32 matmuls, no TF32 rounding).
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cd = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        bx = torch.randint(0, 64, (4, 32), device=dev)
        by = torch.randint(0, 64, (4, 32), device=dev)
        for arm in ('t10_cleanrail_hybrid_w192_8L_grow_ls', 't10_cleanrail_sbipolar_w192_8L_grow_ls'):
            net_r, _ = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
            net_t, _ = t4c.build_scale_arm(arm, seed=101, vocab=c3.VOCAB, length=c3.MAX_SEQ)
            net_t.load_state_dict(net_r.state_dict())
            _set_use_triton(net_r, False)
            _set_use_triton(net_t, True)
            net_r.to(dev).train()
            net_t.to(dev).train()

            sr, _ = t2t.encode_with_means(net_r, bx)
            st, _ = t2t.encode_with_means(net_t, bx)
            lr = net_r.logits(sr[-1])
            lt = net_t.logits(st[-1])
            fwd_diff = float((lr - lt).abs().max())
            self.assertLess(fwd_diff, 1e-3, f'{arm} fwd_diff={fwd_diff}')
            F.cross_entropy(lr.view(-1, c3.VOCAB), by.view(-1)).backward()
            F.cross_entropy(lt.view(-1, c3.VOCAB), by.view(-1)).backward()
            max_gdiff = 0.0
            worst_name = ''
            for (nm, pr), (_, pt) in zip(net_r.named_parameters(), net_t.named_parameters()):
                if pr.grad is not None:
                    dval = float((pr.grad - pt.grad).abs().max())
                    if dval > max_gdiff:
                        max_gdiff = dval
                        worst_name = nm
            print(f'  [PARITY FP32 {arm}] fwd_diff={fwd_diff:.2e} max_grad_diff={max_gdiff:.2e} ({worst_name})')
            self.assertLess(max_gdiff, 5e-3, f'{arm} grad mismatch at {worst_name}: {max_gdiff}')
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cd
        gpu_utils.configure_runtime(dev)

        # 4. 20-step timing check (eager vs fused Triton) on hybrid_w192_8L.
        bench_batch = _dummy_batch(16, seq=128)
        timings = {}
        for label, flag in (('eager_batched', False), ('triton_fused', True)):
            net_b, meta_b = t4c.build_scale_arm('t10_cleanrail_hybrid_w192_8L_grow_ls', seed=101,
                                                vocab=c3.VOCAB, length=c3.MAX_SEQ)
            _set_use_triton(net_b, flag)
            net_b.to(dev).train()
            opt_b = torch.optim.AdamW(net_b.parameters(), lr=0.002)
            for _ in range(5):
                t4c.decoupled_layerskip_step(net_b, opt_b, bench_batch, meta_b['layers'], True, smoothing=0.01)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            for _ in range(20):
                t4c.decoupled_layerskip_step(net_b, opt_b, bench_batch, meta_b['layers'], True, smoothing=0.01)
            torch.cuda.synchronize()
            timings[label] = (time.monotonic() - t0) * 1000.0 / 20.0
        speedup = timings['eager_batched'] / max(1e-6, timings['triton_fused'])
        print(f'  [BENCH hybrid_w192_8L b=16 T=128] eager_batched={timings["eager_batched"]:.2f}ms/step '
              f'triton_fused={timings["triton_fused"]:.2f}ms/step speedup={speedup:.2f}x')


if __name__ == '__main__':
    unittest.main()
