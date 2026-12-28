"""Track 11 tests: CleanRail v2 (PosRoPE, CleanSwiGLU, Zero-Sub Flash exp_ratio Triton),
modern baselines (SwiGLU, TopK-Sparse, Semi-SwiGLU), AST audits, shift invariance,
cross-mode growth, and CUDA FP32/BF16 parity + seq=512 throughput benchmark.
"""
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

from . import cleanrail_v2_kernels as ck2
from . import gpu_utils
from . import track11_real_arch as t11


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


class Track11RealCleanRailTests(unittest.TestCase):
    def test_ast_zero_sub_zero_log_v2(self):
        for obj in (
            t11._pos_rms,
            t11._joint_rms,
            t11._joint_unit,
            t11.apply_pos_rope,
            t11.CleanRailV2Block,
            t11.CleanRailV2LM,
            ck2._ref_flash_exp_ratio_attn,
        ):
            _audit_zero_sub_zero_log(self, obj, obj.__name__)
        if ck2.HAS_TRITON:
            _audit_zero_sub_zero_log(self, ck2._flash_exp_ratio_fwd_kernel, '_flash_exp_ratio_fwd_kernel')

    def test_pos_rope_shift_invariance_and_bounds(self):
        torch.manual_seed(7)
        b, h, t, hd = 2, 4, 24, 32
        qp, qn = t11._joint_unit(torch.rand(b, h, t, hd), torch.rand(b, h, t, hd))
        kp, kn = t11._joint_unit(torch.rand(b, h, t, hd), torch.rand(b, h, t, hd))
        cp, cn, sp, sn = t11.pos_rope_tables(t + 8, hd)

        qrp, qrn = t11.apply_pos_rope(qp, qn, cp, cn, sp, sn)
        krp, krn = t11.apply_pos_rope(kp, kn, cp, cn, sp, sn)
        self.assertGreaterEqual(float(qrp.min()), 0.0)
        self.assertGreaterEqual(float(qrn.min()), 0.0)

        ag = qrp @ krp.transpose(-2, -1) + qrn @ krn.transpose(-2, -1)
        op = qrp @ krn.transpose(-2, -1) + qrn @ krp.transpose(-2, -1)
        self.assertGreaterEqual(float(ag.min()), 0.0)
        self.assertLessEqual(float(ag.max()), 1.0 + 1e-5)
        self.assertGreaterEqual(float(op.min()), 0.0)
        self.assertLessEqual(float(op.max()), 1.0 + 1e-5)

        # Shift by delta=5 positions: net inner product agree(i+5, j+5) - oppose(i+5, j+5)
        # must equal agree(i, j) - oppose(i, j) when vectors are identical.
        v_p, v_n = t11._joint_unit(torch.rand(1, 1, 1, hd), torch.rand(1, 1, 1, hd))
        w_p, w_n = t11._joint_unit(torch.rand(1, 1, 1, hd), torch.rand(1, 1, 1, hd))
        vp = v_p.expand(1, 1, t, hd); vn = v_n.expand(1, 1, t, hd)
        wp = w_p.expand(1, 1, t, hd); wn = w_n.expand(1, 1, t, hd)
        vrp, vrn = t11.apply_pos_rope(vp, vn, cp, cn, sp, sn)
        wrp, wrn = t11.apply_pos_rope(wp, wn, cp, cn, sp, sn)
        diff = (vrp @ wrp.transpose(-2, -1) + vrn @ wrn.transpose(-2, -1)) - (
            vrp @ wrn.transpose(-2, -1) + vrn @ wrp.transpose(-2, -1)
        )
        max_shift_err = float((diff[0, 0, 5:15, 2:12] - diff[0, 0, 0:10, 0:10]).abs().max())
        # Verify exact diagonal shift invariance: (i+5, j+5) vs (i, j).
        errs = [
            abs(float(diff[0, 0, i + 5, j + 5]) - float(diff[0, 0, i, j]))
            for i in range(10) for j in range(10)
        ]
        self.assertLess(max(errs), 1e-5, f'RoPE shift error {max(errs)} (raw {max_shift_err})')

    def test_param_matching_invariants_causality_and_growth(self):
        print('\nTrack 11 parameter counts (vocab=32768):')
        for tier in ('15m', '50m', '125m'):
            counts = {}
            for fam in ('swiglu', 'topk', 'semi_swiglu', 'cleanrail2_hybrid_boltz', 'cleanrail2_hybrid_cswiglu', 'cleanrail2_sbipolar_boltz'):
                net, meta = t11.build_t11_model(f't11_{fam}_{tier}', seed=101, vocab=32768, max_seq=512, use_triton=False)
                counts[fam] = meta['parameters']
                print(f'  t11_{fam}_{tier:4s}: {meta["parameters"]:>12,} params (strict={meta["strict"]}, semi={meta["semi"]})')
            # Keep CleanRail v2 matched closely to SwiGLU (< 15% spread across architectures).
            ref = counts['swiglu']
            for fam, cnt in counts.items():
                self.assertLess(abs(cnt - ref) / ref, 0.15, f'{tier} {fam}: {cnt} vs {ref}')

        # Causality, strictness, mask parity, checkpoint save/load on small vocab for speed.
        bx = torch.randint(0, 128, (2, 20))
        bx_p = bx.clone()
        bx_p[:, 14:] = (bx_p[:, 14:] + 17) % 128
        for fam in ('swiglu', 'topk', 'semi_swiglu', 'cleanrail2_hybrid_boltz', 'cleanrail2_hybrid_cswiglu'):
            net, meta = t11.build_t11_model(f't11_{fam}_15m', seed=101, vocab=256, max_seq=64, use_triton=False)
            net.eval()
            with torch.inference_mode():
                st, hs = net.encode_partial(bx, return_h=True)
                lg = net.logits(st[-1])
                st_p = net.encode_partial(bx_p)
                lg_p = net.logits(st_p[-1])
                self.assertTrue(torch.isfinite(lg).all(), fam)
                self.assertLess(float((lg[:, :14] - lg_p[:, :14]).abs().max()), 1e-4, f'causal {fam}')
                t11.assert_strict_v2_nonneg(net)
                if meta['strict']:
                    self.assertGreaterEqual(float(st[-1].min()), 0.0)
                    self.assertGreaterEqual(float(lg.min()), 0.0)
                    for h in hs:
                        self.assertGreaterEqual(float(h.min()), 0.0)
                mk = {0: torch.ones(net.layers[0].d_ff)}
                act_idx = int(hs[0].abs().sum(dim=(0, 1)).argmax().item())
                mk[0][act_idx] = 0.0
                st_m = net.encode_partial(bx, mlp_masks=mk)
                self.assertGreater(float((st_m[0] - st[0]).abs().max()), 1e-6, f'mask {fam}')

            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / 'm.pt'
                gpu_utils.save_checkpoint(ckpt, meta, net)
                ck = torch.load(ckpt, map_location='cpu', weights_only=False)
                net2, _ = t11.build_t11_model(f't11_{fam}_15m', seed=101, vocab=256, max_seq=64, use_triton=False)
                net2.load_state_dict(ck['weights'])

        # Cross-mode progressive layer growth 4L(uni) -> 6L(uni+sbip) on cleanrail2_hybrid_boltz_15m.
        net_h, _ = t11.build_t11_model('t11_cleanrail2_hybrid_boltz_15m', seed=101, vocab=256, max_seq=64, use_triton=False)
        with torch.inference_mode():
            lscales = [1.0] * 8
            sscales = [0.0] * 8
            pre = net_h.logits(net_h.encode_partial(bx, active_layers=4, layer_scales=lscales, skip_scales=sscales)[-1])
            t11.grow_layers_v2_(net_h, 4, 6)
            lscales[4] = lscales[5] = 0.08
            sscales[4] = sscales[5] = 0.92
            post = net_h.logits(net_h.encode_partial(bx, active_layers=6, layer_scales=lscales, skip_scales=sscales)[-1])
            loss_pre = float(F.cross_entropy(pre[:, :-1].reshape(-1, 256), bx[:, 1:].reshape(-1)))
            loss_post = float(F.cross_entropy(post[:, :-1].reshape(-1, 256), bx[:, 1:].reshape(-1)))
        print(f'  Track 11 cross-mode growth 4L->6L: pre={loss_pre:.4f} post={loss_post:.4f} diff={loss_post - loss_pre:+.4f}')
        self.assertLess(abs(loss_post - loss_pre), 0.25)
        t11.assert_strict_v2_nonneg(net_h)

    def test_cuda_flash_exp_ratio_parity_and_bf16_benchmark(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA not available on this host')
        self.assertTrue(ck2.HAS_TRITON, 'Triton required on CUDA host')
        dev = gpu_utils.resolve_device('cuda')
        gpu_utils.configure_runtime(dev)
        torch.manual_seed(42)

        # 1. Exact FP32 parity (allow_tf32=False) across T in (17, 128, 512).
        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_cd = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        try:
            for t in (17, 128, 512):
                b, h, hd = 2, 4, 32
                qp0, qn0 = t11._joint_unit(torch.rand(b, h, t, hd, device=dev), torch.rand(b, h, t, hd, device=dev))
                kp0, kn0 = t11._joint_unit(torch.rand(b, h, t, hd, device=dev), torch.rand(b, h, t, hd, device=dev))
                vp0 = torch.rand(b, h, t, hd, device=dev)
                vn0 = torch.rand(b, h, t, hd, device=dev)
                tensors_r = [x.clone().detach().requires_grad_(True) for x in (qp0, qn0, kp0, kn0, vp0, vn0)]
                tensors_t = [x.clone().detach().requires_grad_(True) for x in (qp0, qn0, kp0, kn0, vp0, vn0)]

                op_r, on_r = ck2.flash_exp_ratio_attn_op(*tensors_r, scale=16.0, use_triton=False)
                op_t, on_t = ck2.flash_exp_ratio_attn_op(*tensors_t, scale=16.0, use_triton=True)
                fwd_err = max(float((op_r - op_t).abs().max()), float((on_r - on_t).abs().max()))
                self.assertLess(fwd_err, 5e-4, f'FP32 flash fwd t={t}: {fwd_err}')

                gp, gn = torch.randn_like(op_r), torch.randn_like(on_r)
                (op_r * gp + on_r * gn).sum().backward()
                (op_t * gp + on_t * gn).sum().backward()
                bwd_err = max(float((r.grad - tr.grad).abs().max()) for r, tr in zip(tensors_r, tensors_t))
                print(f'  Flash exp_ratio FP32 parity T={t:3d}: fwd={fwd_err:.2e} bwd={bwd_err:.2e}')
                self.assertLess(bwd_err, 1e-3, f'FP32 flash bwd t={t}: {bwd_err}')

            # 2. BF16 parity at T=128 and T=512 (skipped on SM 7.5 T4 without native BF16).
            if torch.cuda.is_bf16_supported():
                for t in (128, 512):
                    b, h, hd = 2, 4, 32
                    qp0, qn0 = t11._joint_unit(torch.rand(b, h, t, hd, device=dev), torch.rand(b, h, t, hd, device=dev))
                    kp0, kn0 = t11._joint_unit(torch.rand(b, h, t, hd, device=dev), torch.rand(b, h, t, hd, device=dev))
                    vp0 = torch.rand(b, h, t, hd, device=dev)
                    vn0 = torch.rand(b, h, t, hd, device=dev)
                    tensors_r = [x.to(torch.bfloat16).detach().requires_grad_(True) for x in (qp0, qn0, kp0, kn0, vp0, vn0)]
                    tensors_t = [x.to(torch.bfloat16).detach().requires_grad_(True) for x in (qp0, qn0, kp0, kn0, vp0, vn0)]
                    op_r, on_r = ck2.flash_exp_ratio_attn_op(*tensors_r, scale=16.0, use_triton=False)
                    op_t, on_t = ck2.flash_exp_ratio_attn_op(*tensors_t, scale=16.0, use_triton=True)
                    fwd_err = max(float((op_r - op_t).abs().max()), float((on_r - on_t).abs().max()))
                    print(f'  Flash exp_ratio BF16 parity T={t:3d}: fwd={fwd_err:.2e}')
                    self.assertLess(fwd_err, 2e-2, f'BF16 flash fwd t={t}: {fwd_err}')
            else:
                print('  Flash exp_ratio BF16 parity skipped (no native BF16 on this GPU)')

            # 3. Full CleanRailV2LM FP32 parity.
            bx = torch.randint(0, 128, (2, 64), device=dev)
            by = torch.randint(0, 128, (2, 64), device=dev)
            net_r, _ = t11.build_t11_model('t11_cleanrail2_hybrid_boltz_15m', seed=101, vocab=256, max_seq=128, use_triton=False)
            net_t, _ = t11.build_t11_model('t11_cleanrail2_hybrid_boltz_15m', seed=101, vocab=256, max_seq=128, use_triton=True)
            net_t.load_state_dict(net_r.state_dict())
            net_r.to(dev).train()
            net_t.to(dev).train()
            lr = net_r(bx)
            lt = net_t(bx)
            m_fwd = float((lr - lt).abs().max().detach())
            F.cross_entropy(lr.reshape(-1, 256), by.reshape(-1)).backward()
            F.cross_entropy(lt.reshape(-1, 256), by.reshape(-1)).backward()
            m_grad = max(float((pr.grad - pt.grad).abs().max()) for pr, pt in zip(net_r.parameters(), net_t.parameters()) if pr.grad is not None)
            print(f'  Full CleanRailV2LM FP32 parity: fwd={m_fwd:.2e} max_grad={m_grad:.2e}')
            self.assertLess(m_fwd, 1e-3)
            self.assertLess(m_grad, 1e-3)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cd

        # 4. 20-step seq=512 throughput benchmark: CleanRailV2 vs SwiGLU (BF16 or FP32 fallback on T4).
        gpu_utils.configure_runtime(dev)
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_label = 'BF16' if use_bf16 else 'FP32'
        bx = torch.randint(0, 1024, (4, 512), device=dev)
        by = torch.randint(0, 1024, (4, 512), device=dev)
        for arm in ('t11_swiglu_15m', 't11_cleanrail2_hybrid_boltz_15m', 't11_cleanrail2_hybrid_cswiglu_15m'):
            net, _ = t11.build_t11_model(arm, seed=101, vocab=32768, max_seq=512, use_triton=True)
            net.to(dev).train()
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    st = net.encode_partial(bx)
                F.cross_entropy(net.logits(st[-1]).float().reshape(-1, 32768), by.reshape(-1)).backward()
                opt.step()
                net.constrain()
            torch.cuda.synchronize()
            t0 = time.monotonic()
            for _ in range(20):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    st = net.encode_partial(bx)
                F.cross_entropy(net.logits(st[-1]).float().reshape(-1, 32768), by.reshape(-1)).backward()
                opt.step()
                net.constrain()
            torch.cuda.synchronize()
            dt = time.monotonic() - t0
            tok_s = (20 * 4 * 512) / dt
            print(f'  Bench {amp_label} seq=512 {arm:36s}: {dt/20*1000:.1f} ms/step ({tok_s:,.0f} tok/s)')
            del net, opt
            torch.cuda.empty_cache()

    def test_end_to_end_curriculum_train_and_eval_sae_rmu(self):
        import json
        import math
        import numpy as np
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        from . import track11_eval as t11e
        from . import track11_train as t11t

        slices = ['stage1_easy', 'general_edu', 'domain_medicine', 'domain_aerospace', 'domain_astrophysics', 'stage3_reasoning']
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / 'corpus'
            odir = Path(td) / 'runs'
            cdir.mkdir(parents=True)
            odir.mkdir(parents=True)

            tok = Tokenizer(models.BPE(unk_token='<|unk|>'))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            trainer = trainers.BpeTrainer(
                vocab_size=300, min_frequency=1,
                special_tokens=['<|pad|>', '<|bos|>', '<|eos|>', '<|unk|>'],
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            )
            tok.train_from_iterator(['hello world patient aircraft galaxy equation ' * 8], trainer=trainer)
            tok.save(str(cdir / 'tokenizer_32k.json'))
            vocab = tok.get_vocab_size()

            rng = np.random.default_rng(123)
            for sp in ('train', 'val'):
                for sl in slices:
                    arr = rng.integers(0, vocab, size=256, dtype=np.uint16)
                    arr.tofile(cdir / f'{sp}_{sl}.bin')
            (cdir / 'manifest.json').write_text(json.dumps(dict(
                tier='unit', vocab_size=vocab, eos_id=2, tokenizer='tokenizer_32k.json', slices=slices,
            )))

            for arm, run_sae in (('t11_swiglu_15m', True), ('t11_cleanrail2_hybrid_boltz_15m', False)):
                res_tr = t11t.train_t11(
                    arm=arm, corpus_dir=cdir, steps=6, batch_size=2, grad_accum=1,
                    seed=101, curriculum=True, use_bf16=False, device='cpu',
                    out_dir=odir, log_every=6, eval_every=0, seq_s1=32, seq_s2=32,
                )
                self.assertTrue(Path(res_tr['ckpt']).exists())
                for v in res_tr['val_ppl'].values():
                    self.assertTrue(math.isfinite(v))

                res_ev = t11e.evaluate_t11(
                    ckpt_path=Path(res_tr['ckpt']), corpus_dir=cdir, split='val',
                    doses=[0, 8], random_seeds=1, seq_len=32, batch_size=2,
                    eval_batches=1, run_sae_rmu=run_sae, device='cpu',
                    out_path=odir / f'eval_{arm}.json',
                )
                for v in res_ev['ppls'].values():
                    self.assertTrue(math.isfinite(v))
                if run_sae:
                    self.assertIn('domain_medicine', res_ev['sae_rmu'])
                    self.assertIn('sae_best', res_ev['sae_rmu']['domain_medicine'])
                    self.assertIn('rmu_best', res_ev['sae_rmu']['domain_medicine'])

    def test_cleanrail_v24_presets_ast_and_backward_compat(self):
        from . import track11_eval as t11e

        bx = torch.randint(0, 128, (2, 20))
        bx_p = bx.clone()
        bx_p[:, 14:] = (bx_p[:, 14:] + 17) % 128
        dev = torch.device('cpu')

        for preset, exp_readout, exp_mlp_min, exp_gate_max in (
            ('v24a', 'sym_ratio', 0.02, 6.0),
            ('v24b', 'sym_ratio', 0.02, 6.0),
            ('v24c', 'sym_ratio', 0.15, 6.0),
            ('v24d', 'divisive', 0.15, 6.0),
            ('v25a', 'sym_ratio', 0.15, 12.0),
        ):
            cfg = t11.CR_PRESETS[preset]
            net, meta = t11.build_t11_model(
                't11_cleanrail2_sbipolar_boltz_15m', seed=101, vocab=256, max_seq=64,
                use_triton=False, cr_cfg=cfg,
            )
            net.eval()
            with torch.inference_mode():
                st = net.encode_partial(bx)
                lg = net.logits(st[-1])
                lg_p = net.logits(net.encode_partial(bx_p)[-1])
            self.assertTrue(torch.isfinite(lg).all(), preset)
            self.assertGreaterEqual(float(lg.min()), 0.0, preset)
            self.assertLess(float((lg[:, :14] - lg_p[:, :14]).abs().max()), 1e-4, f'causal {preset}')
            t11.assert_strict_v2_nonneg(net)
            self.assertEqual(meta['readout_mode'], exp_readout)
            self.assertEqual(net.layers[0].mlp_gate_min, exp_mlp_min)
            self.assertEqual(net.layers[0].gate_max, exp_gate_max)
            self.assertEqual(meta['cr_cfg'], cfg)

            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / f'{preset}.pt'
                gpu_utils.save_checkpoint(ckpt, meta, net)
                net2, _ = t11e._load_t11(ckpt, dev)
                self.assertEqual(net2.readout_mode, exp_readout)
                self.assertEqual(net2.layers[0].mlp_gate_min, exp_mlp_min)
                self.assertEqual(net2.layers[0].gate_max, exp_gate_max)
                with torch.inference_mode():
                    lg2 = net2.logits(net2.encode_partial(bx)[-1])
                self.assertLess(float((lg - lg2).abs().max()), 1e-6, f'reload {preset}')

        # Legacy checkpoint without cr_cfg reloads with divisive readout and gate_max=2.5.
        net_leg, meta_leg = t11.build_t11_model(
            't11_cleanrail2_sbipolar_boltz_15m', seed=101, vocab=256, max_seq=64, use_triton=False,
        )
        self.assertNotIn('cr_cfg', meta_leg)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'legacy.pt'
            gpu_utils.save_checkpoint(ckpt, meta_leg, net_leg)
            net_leg2, _ = t11e._load_t11(ckpt, dev)
            self.assertEqual(net_leg2.readout_mode, 'divisive')
            self.assertEqual(net_leg2.layers[0].gate_max, 2.5)

        # Ensure 125M hero sbipolar model builds cleanly with v24a preset.
        net_125, meta_125 = t11.build_t11_model(
            't11_cleanrail2_sbipolar_boltz_125m', seed=101, vocab=32768, max_seq=512,
            use_triton=False, cr_cfg=t11.CR_PRESETS['v24a'],
        )
        self.assertEqual(net_125.readout_mode, 'sym_ratio')
        self.assertGreater(meta_125['parameters'], 100_000_000)


if __name__ == '__main__':
    unittest.main()
