"""Fused zero-subtraction, zero-log Triton kernels for Track 10 CleanRail.

Provides three custom autograd ops with exact analytic backward kernels on CUDA
and pure-PyTorch fallback on CPU (or when Triton is unavailable / disabled):
  1. boltz_cmr_op(p, n, gamma=4.0, cap=8.0, use_triton=True)
  2. boltz_mlp_act_op(ze, zi, b_inh, gamma=6.0, cap=8.0, use_triton=True)
  3. exp_ratio_attn_op(agree, oppose, prior, scale=12.0, use_triton=True)

Forward kernels are AST-auditable: zero subtraction (ast.Sub), zero non-int
unary minus (ast.USub), and zero log/log1p/log_softmax calls.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def _ref_joint_rms(p: torch.Tensor, n: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    denom = torch.sqrt((p.square().mean(-1, keepdim=True) + n.square().mean(-1, keepdim=True)) * 0.5 + eps)
    return p / denom, n / denom


def _ref_boltz_cmr(p: torch.Tensor, n: torch.Tensor, gamma: float = 4.0, cap: float = 8.0) -> tuple[torch.Tensor, torch.Tensor]:
    pr, nr = _ref_joint_rms(p, n)
    ep = (gamma * pr.clamp_max(cap)).exp()
    en = (gamma * nr.clamp_max(cap)).exp()
    den = ep + en
    gp = ep / den
    gn = en / den
    return pr * (gp * gp), nr * (gn * gn)


def _ref_boltz_mlp_act(ze: torch.Tensor, zi: torch.Tensor, b_inh: torch.Tensor,
                       gamma: float = 6.0, cap: float = 8.0) -> torch.Tensor:
    zer, zir = _ref_joint_rms(ze, zi)
    zit = zir + b_inh
    ee = (gamma * zer.clamp_max(cap)).exp()
    ei = (gamma * zit.clamp_max(cap)).exp()
    g = ee / (ee + ei)
    return zer * (g * g)


def _ref_exp_ratio_attn(agree: torch.Tensor, oppose: torch.Tensor,
                        prior: torch.Tensor, scale: float = 12.0) -> torch.Tensor:
    t = agree.size(-1)
    a = ((scale * agree).exp() / (scale * oppose).exp()) * prior[:, :t, :t]
    return a / a.sum(-1, keepdim=True).clamp_min(1e-30)


if HAS_TRITON:
    @triton.jit
    def _boltz_cmr_fwd_kernel(
        p_ptr, n_ptr, yp_ptr, yn_ptr, inv_rms_ptr,
        D: tl.constexpr, gamma, cap, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        base = row * D + offs
        p = tl.load(p_ptr + base, mask=mask, other=0.0).to(tl.float32)
        n = tl.load(n_ptr + base, mask=mask, other=0.0).to(tl.float32)
        ms = (tl.sum(p * p, axis=0) + tl.sum(n * n, axis=0)) / (2.0 * D)
        inv_rms = tl.rsqrt(ms + 1e-6)
        pr = p * inv_rms
        nr = n * inv_rms
        ep = tl.exp(gamma * tl.minimum(pr, cap))
        en = tl.exp(gamma * tl.minimum(nr, cap))
        den = ep + en
        gp = ep / den
        gn = en / den
        tl.store(yp_ptr + base, pr * gp * gp, mask=mask)
        tl.store(yn_ptr + base, nr * gn * gn, mask=mask)
        tl.store(inv_rms_ptr + row, inv_rms)

    @triton.jit
    def _boltz_cmr_bwd_kernel(
        p_ptr, n_ptr, inv_rms_ptr, gyp_ptr, gyn_ptr, gp_out_ptr, gn_out_ptr,
        D: tl.constexpr, gamma, cap, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        base = row * D + offs
        p = tl.load(p_ptr + base, mask=mask, other=0.0).to(tl.float32)
        n = tl.load(n_ptr + base, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
        gyp = tl.load(gyp_ptr + base, mask=mask, other=0.0).to(tl.float32)
        gyn = tl.load(gyn_ptr + base, mask=mask, other=0.0).to(tl.float32)
        pr = p * inv_rms
        nr = n * inv_rms
        ep = tl.exp(gamma * tl.minimum(pr, cap))
        en = tl.exp(gamma * tl.minimum(nr, cap))
        den = ep + en
        gp = ep / den
        gn = en / den
        u = 2.0 * gamma * gp * gn * (gyp * pr * gp - gyn * nr * gn)
        gpr = gyp * gp * gp + tl.where(pr <= cap, u, 0.0)
        gnr = gyn * gn * gn - tl.where(nr <= cap, u, 0.0)
        gpr = tl.where(mask, gpr, 0.0)
        gnr = tl.where(mask, gnr, 0.0)
        dot = (tl.sum(gpr * pr, axis=0) + tl.sum(gnr * nr, axis=0)) / (2.0 * D)
        tl.store(gp_out_ptr + base, inv_rms * (gpr - pr * dot), mask=mask)
        tl.store(gn_out_ptr + base, inv_rms * (gnr - nr * dot), mask=mask)

    @triton.jit
    def _boltz_mlp_fwd_kernel(
        ze_ptr, zi_ptr, b_ptr, h_ptr, inv_rms_ptr,
        D: tl.constexpr, gamma, cap, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        base = row * D + offs
        ze = tl.load(ze_ptr + base, mask=mask, other=0.0).to(tl.float32)
        zi = tl.load(zi_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b_inh = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ms = (tl.sum(ze * ze, axis=0) + tl.sum(zi * zi, axis=0)) / (2.0 * D)
        inv_rms = tl.rsqrt(ms + 1e-6)
        zer = ze * inv_rms
        zir = zi * inv_rms
        zit = zir + b_inh
        ee = tl.exp(gamma * tl.minimum(zer, cap))
        ei = tl.exp(gamma * tl.minimum(zit, cap))
        g = ee / (ee + ei)
        tl.store(h_ptr + base, zer * g * g, mask=mask)
        tl.store(inv_rms_ptr + row, inv_rms)

    @triton.jit
    def _boltz_mlp_bwd_kernel(
        ze_ptr, zi_ptr, b_ptr, inv_rms_ptr, gh_ptr, gze_ptr, gzi_ptr, gzit_ptr,
        D: tl.constexpr, gamma, cap, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        base = row * D + offs
        ze = tl.load(ze_ptr + base, mask=mask, other=0.0).to(tl.float32)
        zi = tl.load(zi_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b_inh = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
        gh = tl.load(gh_ptr + base, mask=mask, other=0.0).to(tl.float32)
        zer = ze * inv_rms
        zir = zi * inv_rms
        zit = zir + b_inh
        ee = tl.exp(gamma * tl.minimum(zer, cap))
        ei = tl.exp(gamma * tl.minimum(zit, cap))
        den = ee + ei
        g = ee / den
        gi = ei / den
        v = 2.0 * gamma * g * gi * (gh * zer * g)
        gzer = gh * g * g + tl.where(zer <= cap, v, 0.0)
        gzit = tl.where(zit <= cap, -v, 0.0)
        gzer = tl.where(mask, gzer, 0.0)
        gzit = tl.where(mask, gzit, 0.0)
        dot = (tl.sum(gzer * zer, axis=0) + tl.sum(gzit * zir, axis=0)) / (2.0 * D)
        tl.store(gze_ptr + base, inv_rms * (gzer - zer * dot), mask=mask)
        tl.store(gzi_ptr + base, inv_rms * (gzit - zir * dot), mask=mask)
        tl.store(gzit_ptr + base, gzit, mask=mask)

    @triton.jit
    def _exp_ratio_attn_fwd_kernel(
        ag_ptr, op_ptr, pr_ptr, out_ptr,
        H: tl.constexpr, T: tl.constexpr, scale, BLOCK_T: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_T)
        mask = offs < T
        base = row * T + offs
        ht = row % (H * T)
        pr_base = ht * T + offs
        ag = tl.load(ag_ptr + base, mask=mask, other=0.0).to(tl.float32)
        op = tl.load(op_ptr + base, mask=mask, other=0.0).to(tl.float32)
        pr = tl.load(pr_ptr + pr_base, mask=mask, other=0.0).to(tl.float32)
        w = (tl.exp(scale * ag) / tl.exp(scale * op)) * pr
        denom = tl.maximum(tl.sum(w, axis=0), 1e-30)
        tl.store(out_ptr + base, w / denom, mask=mask)

    @triton.jit
    def _exp_ratio_attn_bwd_kernel(
        a_ptr, ga_ptr, gag_ptr, gop_ptr,
        T: tl.constexpr, scale, BLOCK_T: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_T)
        mask = offs < T
        base = row * T + offs
        a = tl.load(a_ptr + base, mask=mask, other=0.0).to(tl.float32)
        ga = tl.load(ga_ptr + base, mask=mask, other=0.0).to(tl.float32)
        s = tl.sum(ga * a, axis=0)
        gag = tl.where(mask, scale * a * (ga - s), 0.0)
        tl.store(gag_ptr + base, gag, mask=mask)
        tl.store(gop_ptr + base, -gag, mask=mask)


class _BoltzCMRFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p: torch.Tensor, n: torch.Tensor, gamma: float, cap: float):
        orig_shape = p.shape
        orig_dtype = p.dtype
        d = orig_shape[-1]
        p2 = p.contiguous().view(-1, d)
        n2 = n.contiguous().view(-1, d)
        rows = p2.size(0)
        yp = torch.empty_like(p2)
        yn = torch.empty_like(n2)
        inv_rms = torch.empty(rows, device=p2.device, dtype=torch.float32)
        block = triton.next_power_of_2(d)
        _boltz_cmr_fwd_kernel[(rows,)](
            p2, n2, yp, yn, inv_rms,
            D=d, gamma=float(gamma), cap=float(cap), BLOCK=block,
        )
        ctx.save_for_backward(p2, n2, inv_rms)
        ctx.d = d
        ctx.block = block
        ctx.gamma = float(gamma)
        ctx.cap = float(cap)
        ctx.orig_shape = orig_shape
        ctx.orig_dtype = orig_dtype
        return yp.view(orig_shape), yn.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_yp: torch.Tensor, grad_yn: torch.Tensor):
        p2, n2, inv_rms = ctx.saved_tensors
        d = ctx.d
        rows = p2.size(0)
        gyp2 = grad_yp.contiguous().view(-1, d)
        gyn2 = grad_yn.contiguous().view(-1, d)
        gp_out = torch.empty_like(p2)
        gn_out = torch.empty_like(n2)
        _boltz_cmr_bwd_kernel[(rows,)](
            p2, n2, inv_rms, gyp2, gyn2, gp_out, gn_out,
            D=d, gamma=ctx.gamma, cap=ctx.cap, BLOCK=ctx.block,
        )
        gp = gp_out.view(ctx.orig_shape).to(ctx.orig_dtype) if ctx.needs_input_grad[0] else None
        gn = gn_out.view(ctx.orig_shape).to(ctx.orig_dtype) if ctx.needs_input_grad[1] else None
        return gp, gn, None, None


class _BoltzMLPActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ze: torch.Tensor, zi: torch.Tensor, b_inh: torch.Tensor, gamma: float, cap: float):
        orig_shape = ze.shape
        orig_dtype = ze.dtype
        d = orig_shape[-1]
        ze2 = ze.contiguous().view(-1, d)
        zi2 = zi.contiguous().view(-1, d)
        b_c = b_inh.contiguous()
        rows = ze2.size(0)
        h = torch.empty_like(ze2)
        inv_rms = torch.empty(rows, device=ze2.device, dtype=torch.float32)
        block = triton.next_power_of_2(d)
        _boltz_mlp_fwd_kernel[(rows,)](
            ze2, zi2, b_c, h, inv_rms,
            D=d, gamma=float(gamma), cap=float(cap), BLOCK=block,
        )
        ctx.save_for_backward(ze2, zi2, b_c, inv_rms)
        ctx.d = d
        ctx.block = block
        ctx.gamma = float(gamma)
        ctx.cap = float(cap)
        ctx.orig_shape = orig_shape
        ctx.orig_dtype = orig_dtype
        ctx.b_dtype = b_inh.dtype
        return h.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor):
        ze2, zi2, b_c, inv_rms = ctx.saved_tensors
        d = ctx.d
        rows = ze2.size(0)
        gh2 = grad_h.contiguous().view(-1, d)
        gze = torch.empty_like(ze2)
        gzi = torch.empty_like(zi2)
        gzit = torch.empty((rows, d), device=ze2.device, dtype=torch.float32)
        _boltz_mlp_bwd_kernel[(rows,)](
            ze2, zi2, b_c, inv_rms, gh2, gze, gzi, gzit,
            D=d, gamma=ctx.gamma, cap=ctx.cap, BLOCK=ctx.block,
        )
        out_ze = gze.view(ctx.orig_shape).to(ctx.orig_dtype) if ctx.needs_input_grad[0] else None
        out_zi = gzi.view(ctx.orig_shape).to(ctx.orig_dtype) if ctx.needs_input_grad[1] else None
        out_b = gzit.sum(dim=0).to(ctx.b_dtype) if ctx.needs_input_grad[2] else None
        return out_ze, out_zi, out_b, None, None


class _ExpRatioAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, agree: torch.Tensor, oppose: torch.Tensor, prior: torch.Tensor, scale: float):
        orig_shape = agree.shape
        orig_dtype = agree.dtype
        h_dim = orig_shape[1]
        t_dim = orig_shape[-1]
        ag_c = agree.contiguous()
        op_c = oppose.contiguous()
        pr_c = prior[:, :t_dim, :t_dim].contiguous()
        out = torch.empty_like(ag_c)
        rows = ag_c.numel() // t_dim
        block_t = triton.next_power_of_2(t_dim)
        _exp_ratio_attn_fwd_kernel[(rows,)](
            ag_c, op_c, pr_c, out,
            H=h_dim, T=t_dim, scale=float(scale), BLOCK_T=block_t,
        )
        ctx.save_for_backward(out)
        ctx.t_dim = t_dim
        ctx.block_t = block_t
        ctx.rows = rows
        ctx.scale = float(scale)
        ctx.orig_shape = orig_shape
        ctx.orig_dtype = orig_dtype
        return out

    @staticmethod
    def backward(ctx, grad_a: torch.Tensor):
        (out,) = ctx.saved_tensors
        ga_c = grad_a.contiguous()
        gag = torch.empty_like(out)
        gop = torch.empty_like(out)
        _exp_ratio_attn_bwd_kernel[(ctx.rows,)](
            out, ga_c, gag, gop,
            T=ctx.t_dim, scale=ctx.scale, BLOCK_T=ctx.block_t,
        )
        out_ag = gag.to(ctx.orig_dtype) if ctx.needs_input_grad[0] else None
        out_op = gop.to(ctx.orig_dtype) if ctx.needs_input_grad[1] else None
        return out_ag, out_op, None, None


def boltz_cmr_op(p: torch.Tensor, n: torch.Tensor, gamma: float = 4.0,
                 cap: float = 8.0, use_triton: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if use_triton and HAS_TRITON and p.is_cuda and p.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return _BoltzCMRFn.apply(p, n, gamma, cap)
    return _ref_boltz_cmr(p, n, gamma, cap)


def boltz_mlp_act_op(ze: torch.Tensor, zi: torch.Tensor, b_inh: torch.Tensor,
                     gamma: float = 6.0, cap: float = 8.0, use_triton: bool = True) -> torch.Tensor:
    if use_triton and HAS_TRITON and ze.is_cuda and ze.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return _BoltzMLPActFn.apply(ze, zi, b_inh, gamma, cap)
    return _ref_boltz_mlp_act(ze, zi, b_inh, gamma, cap)


def exp_ratio_attn_op(agree: torch.Tensor, oppose: torch.Tensor, prior: torch.Tensor,
                      scale: float = 12.0, use_triton: bool = True) -> torch.Tensor:
    if use_triton and HAS_TRITON and agree.is_cuda and agree.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return _ExpRatioAttnFn.apply(agree, oppose, prior, scale)
    return _ref_exp_ratio_attn(agree, oppose, prior, scale)
