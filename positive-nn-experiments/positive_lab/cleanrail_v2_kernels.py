"""Track 11 fused zero-subtraction, zero-log Triton kernels for CleanRail v2.

Re-exports `boltz_cmr_op`, `boltz_mlp_act_op`, and `HAS_TRITON` from Track 10
(`cleanrail_kernels.py`), and adds `flash_exp_ratio_attn_op`: an O(T)-memory
causal FlashAttention-style kernel for dual-rail `exp_ratio` attention.

Key mathematical property:
  When dual-rail queries and keys satisfy q, k >= 0 and ||[qp, qn]||_2 <= 1,
  ||[kp, kn]||_2 <= 1, both `agree = qp·kp + qn·kn` and `oppose = qp·kn + qn·kp`
  lie strictly in [0, 1]. Thus `exp(scale * agree) / exp(scale * oppose)` is
  bounded in [exp(-scale), exp(scale)] and NEVER overflows FP32 — eliminating
  online max-subtraction (`score - max`) completely!

The forward Triton kernel and PyTorch fallback are strictly AST-auditable:
zero `ast.Sub`, zero non-int `ast.USub`, and zero `log*` calls.
"""
from __future__ import annotations

import math

import torch

from .cleanrail_kernels import HAS_TRITON, boltz_cmr_op, boltz_mlp_act_op

if HAS_TRITON:
    import triton
    import triton.language as tl

__all__ = [
    'HAS_TRITON',
    'boltz_cmr_op',
    'boltz_mlp_act_op',
    'flash_exp_ratio_attn_op',
    '_ref_flash_exp_ratio_attn',
]


def _ref_flash_exp_ratio_attn(
    qp: torch.Tensor,
    qn: torch.Tensor,
    kp: torch.Tensor,
    kn: torch.Tensor,
    vp: torch.Tensor,
    vn: torch.Tensor,
    scale: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-subtraction, zero-log reference causal exp-ratio attention."""
    t = qp.size(2)
    orig_dtype = vp.dtype
    qp_f = qp.float()
    qn_f = qn.float()
    kp_f = kp.float()
    kn_f = kn.float()
    vp_f = vp.float()
    vn_f = vn.float()

    ag = qp_f @ kp_f.transpose(-2, -1) + qn_f @ kn_f.transpose(-2, -1)
    op = qp_f @ kn_f.transpose(-2, -1) + qn_f @ kp_f.transpose(-2, -1)
    pos = torch.arange(t, device=qp.device)
    causal = pos[:, None] >= pos[None, :]
    w = torch.where(
        causal,
        (scale * ag.clamp_max(2.0)).exp() / (scale * op.clamp_max(2.0)).exp(),
        torch.zeros((), device=qp.device, dtype=torch.float32),
    )
    denom = w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    a = w / denom
    return (a @ vp_f).to(orig_dtype), (a @ vn_f).to(orig_dtype)


if HAS_TRITON:
    @triton.jit
    def _flash_exp_ratio_fwd_kernel(
        qp_ptr, qn_ptr, kp_ptr, kn_ptr, vp_ptr, vn_ptr,
        op_ptr, on_ptr, l_ptr,
        stride_bh_q, stride_t_q, stride_d_q,
        stride_bh_o, stride_t_o, stride_d_o,
        stride_bh_l, stride_t_l,
        T, HD: tl.constexpr, scale,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_IEEE: tl.constexpr, USE_BF16_DOT: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < HD

        q_base = pid_bh * stride_bh_q
        q_ptrs = offs_m[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
        q_mask = mask_m[:, None] & mask_d[None, :]
        dot_dt: tl.constexpr = tl.bfloat16 if USE_BF16_DOT else tl.float32
        qp = tl.load(qp_ptr + q_base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
        qn = tl.load(qn_ptr + q_base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)

        acc_p = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        acc_n = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        l_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)

        end_n = tl.minimum(T, (pid_m + 1) * BLOCK_M)
        prec: tl.constexpr = 'ieee' if USE_IEEE else 'tf32'
        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            kv_ptrs = offs_n[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
            kv_mask = mask_n[:, None] & mask_d[None, :]
            kp = tl.load(kp_ptr + q_base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
            kn = tl.load(kn_ptr + q_base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
            vp = tl.load(vp_ptr + q_base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
            vn = tl.load(vn_ptr + q_base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)

            if USE_BF16_DOT:
                ag = tl.dot(qp, tl.trans(kp)) + tl.dot(qn, tl.trans(kn))
                op = tl.dot(qp, tl.trans(kn)) + tl.dot(qn, tl.trans(kp))
            else:
                ag = tl.dot(qp, tl.trans(kp), input_precision=prec) + tl.dot(qn, tl.trans(kn), input_precision=prec)
                op = tl.dot(qp, tl.trans(kn), input_precision=prec) + tl.dot(qn, tl.trans(kp), input_precision=prec)
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            w = tl.where(
                valid,
                tl.exp(scale * tl.minimum(ag, 2.0)) / tl.exp(scale * tl.minimum(op, 2.0)),
                0.0,
            )
            l_sum += tl.sum(w, axis=1)
            if USE_BF16_DOT:
                wb = w.to(tl.bfloat16)
                acc_p += tl.dot(wb, vp)
                acc_n += tl.dot(wb, vn)
            else:
                acc_p += tl.dot(w, vp, input_precision=prec)
                acc_n += tl.dot(w, vn, input_precision=prec)

        denom = tl.maximum(l_sum, 1e-30)
        inv_d = 1.0 / denom
        o_base = pid_bh * stride_bh_o
        o_ptrs = offs_m[:, None] * stride_t_o + offs_d[None, :] * stride_d_o
        tl.store(op_ptr + o_base + o_ptrs, acc_p * inv_d[:, None], mask=q_mask)
        tl.store(on_ptr + o_base + o_ptrs, acc_n * inv_d[:, None], mask=q_mask)
        tl.store(l_ptr + pid_bh * stride_bh_l + offs_m * stride_t_l, denom, mask=mask_m)

    @triton.jit
    def _flash_exp_ratio_bwd_dq_kernel(
        qp_ptr, qn_ptr, kp_ptr, kn_ptr, vp_ptr, vn_ptr,
        l_ptr, d_ptr, dop_ptr, don_ptr,
        dqp_ptr, dqn_ptr,
        stride_bh_q, stride_t_q, stride_d_q,
        stride_bh_l, stride_t_l,
        T, HD: tl.constexpr, scale,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < HD
        q_mask = mask_m[:, None] & mask_d[None, :]

        base = pid_bh * stride_bh_q
        q_ptrs = offs_m[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
        qp = tl.load(qp_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(tl.float32)
        qn = tl.load(qn_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(tl.float32)
        dop = tl.load(dop_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(tl.float32)
        don = tl.load(don_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(tl.float32)
        l_i = tl.maximum(tl.load(l_ptr + pid_bh * stride_bh_l + offs_m * stride_t_l, mask=mask_m, other=1.0), 1e-30)
        d_i = tl.load(d_ptr + pid_bh * stride_bh_l + offs_m * stride_t_l, mask=mask_m, other=0.0)

        dqp = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        end_n = tl.minimum(T, (pid_m + 1) * BLOCK_M)
        prec: tl.constexpr = 'ieee' if USE_IEEE else 'tf32'
        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            kv_mask = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = offs_n[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
            kp = tl.load(kp_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            kn = tl.load(kn_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            vp = tl.load(vp_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            vn = tl.load(vn_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

            ag = tl.dot(qp, tl.trans(kp), input_precision=prec) + tl.dot(qn, tl.trans(kn), input_precision=prec)
            op = tl.dot(qp, tl.trans(kn), input_precision=prec) + tl.dot(qn, tl.trans(kp), input_precision=prec)
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            ag_ok = ag <= 2.0
            op_ok = op <= 2.0
            w = tl.where(
                valid,
                tl.exp(scale * tl.minimum(ag, 2.0)) / tl.exp(scale * tl.minimum(op, 2.0)),
                0.0,
            )
            a = w / l_i[:, None]
            dp = tl.dot(dop, tl.trans(vp), input_precision=prec) + tl.dot(don, tl.trans(vn), input_precision=prec)
            ds = scale * a * (dp - d_i[:, None])
            ds_ag = tl.where(ag_ok, ds, 0.0)
            ds_op = tl.where(op_ok, ds, 0.0)
            dqp += tl.dot(ds_ag, kp, input_precision=prec) - tl.dot(ds_op, kn, input_precision=prec)
            # If ag and op are both uncapped, dqn == -dqp exactly; compute explicitly for exact cap semantics.
        dqn = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            kv_mask = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = offs_n[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
            kp = tl.load(kp_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            kn = tl.load(kn_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            vp = tl.load(vp_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            vn = tl.load(vn_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(tl.float32)

            ag = tl.dot(qp, tl.trans(kp), input_precision=prec) + tl.dot(qn, tl.trans(kn), input_precision=prec)
            op = tl.dot(qp, tl.trans(kn), input_precision=prec) + tl.dot(qn, tl.trans(kp), input_precision=prec)
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            ag_ok = ag <= 2.0
            op_ok = op <= 2.0
            w = tl.where(
                valid,
                tl.exp(scale * tl.minimum(ag, 2.0)) / tl.exp(scale * tl.minimum(op, 2.0)),
                0.0,
            )
            a = w / l_i[:, None]
            dp = tl.dot(dop, tl.trans(vp), input_precision=prec) + tl.dot(don, tl.trans(vn), input_precision=prec)
            ds = scale * a * (dp - d_i[:, None])
            ds_ag = tl.where(ag_ok, ds, 0.0)
            ds_op = tl.where(op_ok, ds, 0.0)
            dqn += tl.dot(ds_ag, kn, input_precision=prec) - tl.dot(ds_op, kp, input_precision=prec)

        tl.store(dqp_ptr + base + q_ptrs, dqp, mask=q_mask)
        tl.store(dqn_ptr + base + q_ptrs, dqn, mask=q_mask)

    @triton.jit
    def _flash_exp_ratio_bwd_dq_fast_kernel(
        qp_ptr, qn_ptr, kp_ptr, kn_ptr, vp_ptr, vn_ptr,
        l_ptr, d_ptr, dop_ptr, don_ptr,
        dqp_ptr, dqn_ptr,
        stride_bh_q, stride_t_q, stride_d_q,
        stride_bh_l, stride_t_l,
        T, HD: tl.constexpr, scale,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_IEEE: tl.constexpr, USE_BF16_DOT: tl.constexpr,
    ):
        """Single-pass dq kernel (exact because agree, oppose <= 1.0 < 2.0)."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < HD
        q_mask = mask_m[:, None] & mask_d[None, :]

        base = pid_bh * stride_bh_q
        q_ptrs = offs_m[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
        dot_dt: tl.constexpr = tl.bfloat16 if USE_BF16_DOT else tl.float32
        qp = tl.load(qp_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
        qn = tl.load(qn_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
        dop = tl.load(dop_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
        don = tl.load(don_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
        l_i = tl.maximum(tl.load(l_ptr + pid_bh * stride_bh_l + offs_m * stride_t_l, mask=mask_m, other=1.0), 1e-30)
        d_i = tl.load(d_ptr + pid_bh * stride_bh_l + offs_m * stride_t_l, mask=mask_m, other=0.0)

        dqp = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        end_n = tl.minimum(T, (pid_m + 1) * BLOCK_M)
        prec: tl.constexpr = 'ieee' if USE_IEEE else 'tf32'
        for start_n in range(0, end_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            kv_mask = mask_n[:, None] & mask_d[None, :]
            kv_ptrs = offs_n[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
            kp = tl.load(kp_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
            kn = tl.load(kn_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
            vp = tl.load(vp_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
            vn = tl.load(vn_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)

            if USE_BF16_DOT:
                ag = tl.dot(qp, tl.trans(kp)) + tl.dot(qn, tl.trans(kn))
                op = tl.dot(qp, tl.trans(kn)) + tl.dot(qn, tl.trans(kp))
            else:
                ag = tl.dot(qp, tl.trans(kp), input_precision=prec) + tl.dot(qn, tl.trans(kn), input_precision=prec)
                op = tl.dot(qp, tl.trans(kn), input_precision=prec) + tl.dot(qn, tl.trans(kp), input_precision=prec)
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            w = tl.where(
                valid,
                tl.exp(scale * tl.minimum(ag, 2.0)) / tl.exp(scale * tl.minimum(op, 2.0)),
                0.0,
            )
            a = w / l_i[:, None]
            if USE_BF16_DOT:
                dp = tl.dot(dop, tl.trans(vp)) + tl.dot(don, tl.trans(vn))
                ds = scale * a * (dp - d_i[:, None])
                k_diff = (kp.to(tl.float32) - kn.to(tl.float32)).to(tl.bfloat16)
                dqp += tl.dot(ds.to(tl.bfloat16), k_diff)
            else:
                dp = tl.dot(dop, tl.trans(vp), input_precision=prec) + tl.dot(don, tl.trans(vn), input_precision=prec)
                ds = scale * a * (dp - d_i[:, None])
                dqp += tl.dot(ds, kp - kn, input_precision=prec)

        tl.store(dqp_ptr + base + q_ptrs, dqp, mask=q_mask)
        tl.store(dqn_ptr + base + q_ptrs, -dqp, mask=q_mask)

    @triton.jit
    def _flash_exp_ratio_bwd_dkv_kernel(
        qp_ptr, qn_ptr, kp_ptr, kn_ptr, vp_ptr, vn_ptr,
        l_ptr, d_ptr, dop_ptr, don_ptr,
        dkp_ptr, dkn_ptr, dvp_ptr, dvn_ptr,
        stride_bh_q, stride_t_q, stride_d_q,
        stride_bh_l, stride_t_l,
        T, HD: tl.constexpr, scale,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
        USE_IEEE: tl.constexpr, USE_BF16_DOT: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < T
        mask_d = offs_d < HD
        kv_mask = mask_n[:, None] & mask_d[None, :]

        base = pid_bh * stride_bh_q
        kv_ptrs = offs_n[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
        dot_dt: tl.constexpr = tl.bfloat16 if USE_BF16_DOT else tl.float32
        kp = tl.load(kp_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
        kn = tl.load(kn_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
        vp = tl.load(vp_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)
        vn = tl.load(vn_ptr + base + kv_ptrs, mask=kv_mask, other=0.0).to(dot_dt)

        dkp = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dvp = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dvn = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

        prec: tl.constexpr = 'ieee' if USE_IEEE else 'tf32'
        for start_m in range(pid_n * BLOCK_N, T, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < T
            q_mask = mask_m[:, None] & mask_d[None, :]
            q_ptrs = offs_m[:, None] * stride_t_q + offs_d[None, :] * stride_d_q
            qp = tl.load(qp_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
            qn = tl.load(qn_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
            dop = tl.load(dop_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
            don = tl.load(don_ptr + base + q_ptrs, mask=q_mask, other=0.0).to(dot_dt)
            l_i = tl.maximum(tl.load(l_ptr + pid_bh * stride_bh_l + offs_m * stride_t_l, mask=mask_m, other=1.0), 1e-30)
            d_i = tl.load(d_ptr + pid_bh * stride_bh_l + offs_m * stride_t_l, mask=mask_m, other=0.0)

            if USE_BF16_DOT:
                ag = tl.dot(qp, tl.trans(kp)) + tl.dot(qn, tl.trans(kn))
                op = tl.dot(qp, tl.trans(kn)) + tl.dot(qn, tl.trans(kp))
            else:
                ag = tl.dot(qp, tl.trans(kp), input_precision=prec) + tl.dot(qn, tl.trans(kn), input_precision=prec)
                op = tl.dot(qp, tl.trans(kn), input_precision=prec) + tl.dot(qn, tl.trans(kp), input_precision=prec)
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_m[:, None] & mask_n[None, :]
            w = tl.where(
                valid,
                tl.exp(scale * tl.minimum(ag, 2.0)) / tl.exp(scale * tl.minimum(op, 2.0)),
                0.0,
            )
            a = w / l_i[:, None]
            if USE_BF16_DOT:
                dp = tl.dot(dop, tl.trans(vp)) + tl.dot(don, tl.trans(vn))
                ds = scale * a * (dp - d_i[:, None])
                a_b = a.to(tl.bfloat16)
                dvp += tl.dot(tl.trans(a_b), dop)
                dvn += tl.dot(tl.trans(a_b), don)
                q_diff = (qp.to(tl.float32) - qn.to(tl.float32)).to(tl.bfloat16)
                dkp += tl.dot(tl.trans(ds.to(tl.bfloat16)), q_diff)
            else:
                dp = tl.dot(dop, tl.trans(vp), input_precision=prec) + tl.dot(don, tl.trans(vn), input_precision=prec)
                ds = scale * a * (dp - d_i[:, None])
                dvp += tl.dot(tl.trans(a), dop, input_precision=prec)
                dvn += tl.dot(tl.trans(a), don, input_precision=prec)
                dkp += tl.dot(tl.trans(ds), qp - qn, input_precision=prec)

        tl.store(dkp_ptr + base + kv_ptrs, dkp, mask=kv_mask)
        tl.store(dkn_ptr + base + kv_ptrs, -dkp, mask=kv_mask)
        tl.store(dvp_ptr + base + kv_ptrs, dvp, mask=kv_mask)
        tl.store(dvn_ptr + base + kv_ptrs, dvn, mask=kv_mask)


class _FlashExpRatioAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qp: torch.Tensor, qn: torch.Tensor,
                kp: torch.Tensor, kn: torch.Tensor,
                vp: torch.Tensor, vn: torch.Tensor, scale: float):
        orig_dtype = vp.dtype
        b, h, t, hd = qp.shape
        bh = b * h
        qp_c = qp.contiguous().view(bh, t, hd)
        qn_c = qn.contiguous().view(bh, t, hd)
        kp_c = kp.contiguous().view(bh, t, hd)
        kn_c = kn.contiguous().view(bh, t, hd)
        vp_c = vp.contiguous().view(bh, t, hd)
        vn_c = vn.contiguous().view(bh, t, hd)

        out_p = torch.empty_like(vp_c)
        out_n = torch.empty_like(vn_c)
        l_sum = torch.empty((bh, t), device=qp.device, dtype=torch.float32)

        use_bf16_dot = (orig_dtype == torch.bfloat16)
        block_m = 64 if (use_bf16_dot and t >= 128) else 32
        block_n = 64 if (use_bf16_dot and t >= 128) else 32
        block_d = max(16, triton.next_power_of_2(hd))
        use_ieee = (orig_dtype == torch.float32) and (not torch.backends.cuda.matmul.allow_tf32)
        grid = (triton.cdiv(t, block_m), bh)
        _flash_exp_ratio_fwd_kernel[grid](
            qp_c, qn_c, kp_c, kn_c, vp_c, vn_c,
            out_p, out_n, l_sum,
            qp_c.stride(0), qp_c.stride(1), qp_c.stride(2),
            out_p.stride(0), out_p.stride(1), out_p.stride(2),
            l_sum.stride(0), l_sum.stride(1),
            t, HD=hd, scale=float(scale),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=block_d,
            USE_IEEE=use_ieee, USE_BF16_DOT=use_bf16_dot,
        )
        ctx.save_for_backward(qp_c, qn_c, kp_c, kn_c, vp_c, vn_c, out_p, out_n, l_sum)
        ctx.shape = (b, h, t, hd)
        ctx.bh = bh
        ctx.t = t
        ctx.hd = hd
        ctx.block_m = block_m
        ctx.block_n = block_n
        ctx.block_d = block_d
        ctx.scale = float(scale)
        ctx.orig_dtype = orig_dtype
        ctx.use_ieee = use_ieee
        ctx.use_bf16_dot = use_bf16_dot
        return out_p.view(b, h, t, hd), out_n.view(b, h, t, hd)

    @staticmethod
    def backward(ctx, grad_op: torch.Tensor, grad_on: torch.Tensor):
        qp_c, qn_c, kp_c, kn_c, vp_c, vn_c, out_p, out_n, l_sum = ctx.saved_tensors
        b, h, t, hd = ctx.shape
        bh = ctx.bh
        dop = grad_op.contiguous().view(bh, t, hd)
        don = grad_on.contiguous().view(bh, t, hd)
        d_i = (out_p.float() * dop.float() + out_n.float() * don.float()).sum(dim=-1).contiguous()

        dqp = torch.empty_like(qp_c)
        dqn = torch.empty_like(qn_c)
        dkp = torch.empty_like(kp_c)
        dkn = torch.empty_like(kn_c)
        dvp = torch.empty_like(vp_c)
        dvn = torch.empty_like(vn_c)

        bwd_m = 32
        bwd_n = 32
        grid_q = (triton.cdiv(t, bwd_m), bh)
        grid_k = (triton.cdiv(t, bwd_n), bh)
        _flash_exp_ratio_bwd_dq_fast_kernel[grid_q](
            qp_c, qn_c, kp_c, kn_c, vp_c, vn_c,
            l_sum, d_i, dop, don,
            dqp, dqn,
            qp_c.stride(0), qp_c.stride(1), qp_c.stride(2),
            l_sum.stride(0), l_sum.stride(1),
            t, HD=hd, scale=ctx.scale,
            BLOCK_M=bwd_m, BLOCK_N=bwd_n, BLOCK_D=ctx.block_d,
            USE_IEEE=ctx.use_ieee, USE_BF16_DOT=ctx.use_bf16_dot,
        )
        _flash_exp_ratio_bwd_dkv_kernel[grid_k](
            qp_c, qn_c, kp_c, kn_c, vp_c, vn_c,
            l_sum, d_i, dop, don,
            dkp, dkn, dvp, dvn,
            qp_c.stride(0), qp_c.stride(1), qp_c.stride(2),
            l_sum.stride(0), l_sum.stride(1),
            t, HD=hd, scale=ctx.scale,
            BLOCK_M=bwd_m, BLOCK_N=bwd_n, BLOCK_D=ctx.block_d,
            USE_IEEE=ctx.use_ieee, USE_BF16_DOT=ctx.use_bf16_dot,
        )
        dt = ctx.orig_dtype
        return (
            dqp.view(b, h, t, hd).to(dt) if ctx.needs_input_grad[0] else None,
            dqn.view(b, h, t, hd).to(dt) if ctx.needs_input_grad[1] else None,
            dkp.view(b, h, t, hd).to(dt) if ctx.needs_input_grad[2] else None,
            dkn.view(b, h, t, hd).to(dt) if ctx.needs_input_grad[3] else None,
            dvp.view(b, h, t, hd).to(dt) if ctx.needs_input_grad[4] else None,
            dvn.view(b, h, t, hd).to(dt) if ctx.needs_input_grad[5] else None,
            None,
        )


def flash_exp_ratio_attn_op(
    qp: torch.Tensor,
    qn: torch.Tensor,
    kp: torch.Tensor,
    kn: torch.Tensor,
    vp: torch.Tensor,
    vn: torch.Tensor,
    scale: float = 16.0,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(T)-memory causal zero-subtraction dual-rail exp-ratio attention."""
    hd = qp.size(-1)
    if (
        use_triton
        and HAS_TRITON
        and qp.is_cuda
        and hd >= 16
        and qp.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        return _FlashExpRatioAttnFn.apply(qp, qn, kp, kn, vp, vn, float(scale))
    return _ref_flash_exp_ratio_attn(qp, qn, kp, kn, vp, vn, float(scale))
