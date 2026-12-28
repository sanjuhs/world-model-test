"""Track 11 real-English architectures: CleanRail v2 (PosRoPE + CleanSwiGLU +
Zero-Sub Flash exp_ratio) and matched modern baselines (SwiGLU+RoPE, TopK-Sparse,
Semi-SwiGLU) for 15M / 50M / 125M real-text scaling and interpretability studies.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .cleanrail_v2_kernels import (
    boltz_cmr_op,
    boltz_mlp_act_op,
    flash_exp_ratio_attn_op,
)

# ---------------------------------------------------------------------------
# Helpers (zero-sub helpers are strictly AST-auditable)
# ---------------------------------------------------------------------------

def _pos_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _joint_rms(p: torch.Tensor, n: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    ms = (p.square().mean(dim=-1, keepdim=True) + n.square().mean(dim=-1, keepdim=True)) * 0.5
    inv = torch.rsqrt(ms + eps)
    return p * inv, n * inv


def _joint_unit(p: torch.Tensor, n: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    inv = torch.rsqrt(p.square().sum(dim=-1, keepdim=True) + n.square().sum(dim=-1, keepdim=True) + eps)
    return p * inv, n * inv


def _disjoint_dual_emb(vocab: int, d_rail: int) -> tuple[nn.Parameter, nn.Parameter]:
    raw = torch.randn(vocab, d_rail)
    p = raw.clamp(min=0.0)
    n = (-raw).clamp(min=0.0)
    rn = torch.sqrt(p.square().sum(dim=1, keepdim=True) + n.square().sum(dim=1, keepdim=True)).clamp_min(1e-8)
    return nn.Parameter(p / rn), nn.Parameter(n / rn)


def _disjoint_dual_weight(in_d: int, out_d: int) -> tuple[nn.Parameter, nn.Parameter]:
    raw = torch.randn(in_d, out_d)
    ws = raw.clamp(min=0.0)
    wc = (-raw).clamp(min=0.0)
    cn = torch.sqrt(ws.square().sum(dim=0, keepdim=True) + wc.square().sum(dim=0, keepdim=True)).clamp_min(1e-8)
    return nn.Parameter(ws / cn), nn.Parameter(wc / cn)


def _sparse_pos_weight(in_d: int, out_d: int, density: float = 0.08) -> nn.Parameter:
    w = torch.rand(in_d, out_d)
    mask = (torch.rand(in_d, out_d) < density).float()
    # Ensure no output column is all zero.
    empty = mask.sum(dim=0) == 0
    if empty.any():
        ridx = torch.randint(0, in_d, (int(empty.sum().item()),))
        cidx = torch.nonzero(empty, as_tuple=False).squeeze(-1)
        mask[ridx, cidx] = 1.0
    w = w * mask
    w = w / w.norm(dim=0, keepdim=True).clamp_min(1e-8)
    return nn.Parameter(w)


def _sparse_dual_weight(in_d: int, out_d: int, density: float = 0.08) -> tuple[nn.Parameter, nn.Parameter]:
    raw = torch.randn(in_d, out_d)
    mask = (torch.rand(in_d, out_d) < density).float()
    empty = mask.sum(dim=0) == 0
    if empty.any():
        ridx = torch.randint(0, in_d, (int(empty.sum().item()),))
        cidx = torch.nonzero(empty, as_tuple=False).squeeze(-1)
        mask[ridx, cidx] = 1.0
    ws = raw.clamp(min=0.0) * mask
    wc = (-raw).clamp(min=0.0) * mask
    cn = torch.sqrt(ws.square().sum(dim=0, keepdim=True) + wc.square().sum(dim=0, keepdim=True)).clamp_min(1e-8)
    return nn.Parameter(ws / cn), nn.Parameter(wc / cn)


def standard_rope_tables(max_seq: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_seq, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos(), freqs.sin()


def pos_rope_tables(max_seq: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cos, sin = standard_rope_tables(max_seq, head_dim, base=base)
    return cos.clamp(min=0.0), (-cos).clamp(min=0.0), sin.clamp(min=0.0), (-sin).clamp(min=0.0)


def _apply_standard_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.size(2)
    hd = x.size(-1)
    c = cos[:t].to(x.dtype).view(1, 1, t, hd // 2)
    s = sin[:t].to(x.dtype).view(1, 1, t, hd // 2)
    xe, xo = x.split(hd // 2, dim=-1)
    ye = xe * c - xo * s
    yo = xe * s + xo * c
    return torch.cat([ye, yo], dim=-1)


def apply_pos_rope(
    xp: torch.Tensor,
    xn: torch.Tensor,
    cos_p: torch.Tensor,
    cos_n: torch.Tensor,
    sin_p: torch.Tensor,
    sin_n: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-subtraction, zero-log Dual-Rail RoPE with 1/sqrt(2) norm preservation."""
    t = xp.size(2)
    hd = xp.size(-1)
    half = hd // 2
    cp = cos_p[:t].to(xp.dtype).view(1, 1, t, half)
    cn = cos_n[:t].to(xp.dtype).view(1, 1, t, half)
    sp = sin_p[:t].to(xp.dtype).view(1, 1, t, half)
    sn = sin_n[:t].to(xp.dtype).view(1, 1, t, half)

    xp_e, xp_o = xp.split(half, dim=-1)
    xn_e, xn_o = xn.split(half, dim=-1)

    yp_e = (xp_e * cp + xn_e * cn) + (xn_o * sp + xp_o * sn)
    yn_e = (xn_e * cp + xp_e * cn) + (xp_o * sp + xn_o * sn)
    yp_o = (xp_e * sp + xn_e * sn) + (xp_o * cp + xn_o * cn)
    yn_o = (xn_e * sp + xp_e * sn) + (xn_o * cp + xp_o * cn)

    inv_rt2 = 0.7071067811865476
    return torch.cat([yp_e, yp_o], dim=-1) * inv_rt2, torch.cat([yn_e, yn_o], dim=-1) * inv_rt2


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


# ---------------------------------------------------------------------------
# Baseline 1: Modern Signed Transformer (SwiGLU + RoPE + RMSNorm + SDPA)
# ---------------------------------------------------------------------------

class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.d_ff = d_ff
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                layer_scale: float = 1.0, mlp_mask: torch.Tensor | None = None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = _apply_standard_rope(q.view(b, t, self.heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_standard_rope(k.view(b, t, self.heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = self.proj(att.transpose(1, 2).reshape(b, t, d))
        u = x + float(layer_scale) * att

        nu = self.norm2(u)
        h = F.silu(self.w_gate(nu)) * self.w_up(nu)
        h_eff = h if mlp_mask is None else (h * mlp_mask)
        y = u + float(layer_scale) * self.w_down(h_eff)
        return y, h


class SwiGLULM(nn.Module):
    def __init__(self, kind: str, vocab: int, d_model: int = 256, layers: int = 8,
                 heads: int = 4, d_ff: int = 768, max_seq: int = 512):
        super().__init__()
        self.kind = kind
        self.vocab = vocab
        self.d_model = d_model
        self.dim = d_model
        self.heads = heads
        self.d_ff = d_ff
        self.max_seq = max_seq
        self.strict = False
        self.semi = False
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([SwiGLUBlock(d_model, heads, d_ff) for _ in range(layers)])
        self.norm_f = RMSNorm(d_model)
        cos, sin = standard_rope_tables(max_seq, d_model // heads)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def constrain(self) -> None:
        return

    def encode_partial(self, ids: torch.Tensor, active_layers: int | None = None,
                       layer_scales: list[float] | None = None,
                       mlp_masks: dict[int, torch.Tensor] | None = None,
                       return_h: bool = False):
        n_act = len(self.layers) if active_layers is None else int(active_layers)
        x = self.emb(ids)
        states, hs = [], []
        for i in range(n_act):
            ls = 1.0 if layer_scales is None else float(layer_scales[i])
            mk = None if mlp_masks is None else mlp_masks.get(i)
            x, h = self.layers[i](x, self.rope_cos, self.rope_sin, layer_scale=ls, mlp_mask=mk)
            states.append(x)
            if return_h:
                hs.append(h)
        return (states, hs) if return_h else states

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        return F.linear(self.norm_f(state), self.emb.weight)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode_partial(ids)[-1])


# ---------------------------------------------------------------------------
# Baseline 2: TopK-Sparse Nonnegative MLP (signed weights, arXiv:2610.19907)
# ---------------------------------------------------------------------------

class TopKSparseBlock(nn.Module):
    def __init__(self, d_model: int, heads: int, d_ff: int, topk: int | None = None):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.d_ff = d_ff
        self.topk = max(16, d_ff // 16) if topk is None else int(topk)
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_up = nn.Linear(d_model, d_ff, bias=True)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                layer_scale: float = 1.0, mlp_mask: torch.Tensor | None = None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = _apply_standard_rope(q.view(b, t, self.heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_standard_rope(k.view(b, t, self.heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = self.proj(att.transpose(1, 2).reshape(b, t, d))
        u = x + float(layer_scale) * att

        pre = F.relu(self.w_up(self.norm2(u)))
        k_eff = min(self.topk, pre.size(-1))
        vals, idxs = torch.topk(pre, k_eff, dim=-1)
        h = torch.zeros_like(pre).scatter(-1, idxs, vals)
        h_eff = h if mlp_mask is None else (h * mlp_mask)
        y = u + float(layer_scale) * self.w_down(h_eff)
        return y, h


class TopKSparseLM(nn.Module):
    def __init__(self, kind: str, vocab: int, d_model: int = 256, layers: int = 8,
                 heads: int = 4, d_ff: int = 1024, max_seq: int = 512, topk: int | None = None):
        super().__init__()
        self.kind = kind
        self.vocab = vocab
        self.d_model = d_model
        self.dim = d_model
        self.heads = heads
        self.d_ff = d_ff
        self.max_seq = max_seq
        self.strict = False
        self.semi = False
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([TopKSparseBlock(d_model, heads, d_ff, topk=topk) for _ in range(layers)])
        self.norm_f = RMSNorm(d_model)
        cos, sin = standard_rope_tables(max_seq, d_model // heads)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, 'bias', None) is not None:
                nn.init.zeros_(m.bias)

    @torch.no_grad()
    def constrain(self) -> None:
        return

    def encode_partial(self, ids: torch.Tensor, active_layers: int | None = None,
                       layer_scales: list[float] | None = None,
                       mlp_masks: dict[int, torch.Tensor] | None = None,
                       return_h: bool = False):
        n_act = len(self.layers) if active_layers is None else int(active_layers)
        x = self.emb(ids)
        states, hs = [], []
        for i in range(n_act):
            ls = 1.0 if layer_scales is None else float(layer_scales[i])
            mk = None if mlp_masks is None else mlp_masks.get(i)
            x, h = self.layers[i](x, self.rope_cos, self.rope_sin, layer_scale=ls, mlp_mask=mk)
            states.append(x)
            if return_h:
                hs.append(h)
        return (states, hs) if return_h else states

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        return F.linear(self.norm_f(state), self.emb.weight)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode_partial(ids)[-1])


# ---------------------------------------------------------------------------
# Baseline 3: Semi-Nonnegative Gated MLP (Semi-SwiGLU)
# ---------------------------------------------------------------------------

class SemiSwiGLUBlock(nn.Module):
    """ReLU × ReLU block shared by the original Semi arm and its matched signed control."""

    def __init__(self, d_model: int, heads: int, d_ff: int, *, nonnegative_down: bool = True):
        super().__init__()
        self.nonnegative_down = nonnegative_down
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.d_ff = d_ff
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        w_down = torch.rand(d_ff, d_model)
        w_down = w_down / w_down.norm(dim=0, keepdim=True).clamp_min(1e-8)
        self.w_down = nn.Parameter(w_down)
        self.down_scale = nn.Parameter(torch.full((d_model,), 0.25))

    @torch.no_grad()
    def constrain(self) -> None:
        if self.nonnegative_down:
            self.w_down.clamp_(min=0.0)
        self.w_down.div_(self.w_down.norm(dim=0, keepdim=True).clamp_min(1e-8))
        self.down_scale.clamp_(0.05, 4.0)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                layer_scale: float = 1.0, mlp_mask: torch.Tensor | None = None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = _apply_standard_rope(q.view(b, t, self.heads, self.head_dim).transpose(1, 2), cos, sin)
        k = _apply_standard_rope(k.view(b, t, self.heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = self.proj(att.transpose(1, 2).reshape(b, t, d))
        u = x + float(layer_scale) * att

        nu = self.norm2(u)
        h = F.relu(self.w_gate(nu)) * F.relu(self.w_up(nu))
        h_eff = h if mlp_mask is None else (h * mlp_mask)
        y = u + float(layer_scale) * ((h_eff @ self.w_down) * self.down_scale)
        return y, h


class SemiSwiGLULM(nn.Module):
    def __init__(self, kind: str, vocab: int, d_model: int = 256, layers: int = 8,
                 heads: int = 4, d_ff: int = 768, max_seq: int = 512, *,
                 nonnegative_down: bool = True):
        super().__init__()
        self.kind = kind
        self.vocab = vocab
        self.d_model = d_model
        self.dim = d_model
        self.heads = heads
        self.d_ff = d_ff
        self.max_seq = max_seq
        self.strict = False
        self.semi = nonnegative_down
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([
            SemiSwiGLUBlock(d_model, heads, d_ff, nonnegative_down=nonnegative_down)
            for _ in range(layers)
        ])
        self.norm_f = RMSNorm(d_model)
        cos, sin = standard_rope_tables(max_seq, d_model // heads)
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)
        self.apply(self._init_weights)
        self.constrain()

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def constrain(self) -> None:
        for layer in self.layers:
            layer.constrain()

    def encode_partial(self, ids: torch.Tensor, active_layers: int | None = None,
                       layer_scales: list[float] | None = None,
                       mlp_masks: dict[int, torch.Tensor] | None = None,
                       return_h: bool = False):
        n_act = len(self.layers) if active_layers is None else int(active_layers)
        x = self.emb(ids)
        states, hs = [], []
        for i in range(n_act):
            ls = 1.0 if layer_scales is None else float(layer_scales[i])
            mk = None if mlp_masks is None else mlp_masks.get(i)
            x, h = self.layers[i](x, self.rope_cos, self.rope_sin, layer_scale=ls, mlp_mask=mk)
            states.append(x)
            if return_h:
                hs.append(h)
        return (states, hs) if return_h else states

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        return F.linear(self.norm_f(state), self.emb.weight)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode_partial(ids)[-1])


# ---------------------------------------------------------------------------
# Flagship: CleanRail v2 (100% AST-Audited Zero-Subtraction, Zero-Log)
# ---------------------------------------------------------------------------

class CleanRailV2Block(nn.Module):
    """Strict zero-subtraction block: PosRoPE + Flash exp_ratio + Boltz / CleanSwiGLU MLP."""

    def __init__(self, d_rail: int, heads: int, d_ff: int,
                 mlp_mode: str = 'unipolar', mlp_variant: str = 'boltz',
                 attn_scale: float = 16.0, cmr_gamma: float = 4.0, mlp_gamma: float = 6.0,
                 b_inh_init: float = 0.25, b_inh_min: float = 0.0,
                 down_density: float = 0.08, att_gate_min: float = 0.20,
                 mlp_gate_min: float = 0.15, gate_max: float = 2.5,
                 use_triton: bool = True):
        super().__init__()
        if mlp_mode not in ('unipolar', 'bipolar', 'sparse_bipolar'):
            raise ValueError(f'Unknown mlp_mode: {mlp_mode}')
        if mlp_variant not in ('boltz', 'clean_swiglu'):
            raise ValueError(f'Unknown mlp_variant: {mlp_variant}')
        self.d_rail = d_rail
        self.d_ff = d_ff
        self.heads = heads
        self.head_dim = d_rail // heads
        self.mlp_mode = mlp_mode
        self.mlp_variant = mlp_variant
        self.attn_scale = float(attn_scale)
        self.cmr_gamma = float(cmr_gamma)
        self.mlp_gamma = float(mlp_gamma)
        self.b_inh_min = float(b_inh_min)
        self.down_density = float(down_density)
        self.att_gate_min = float(att_gate_min)
        self.mlp_gate_min = float(mlp_gate_min)
        self.gate_max = float(gate_max)
        self.use_triton = bool(use_triton)

        self.qs, self.qc = _disjoint_dual_weight(d_rail, d_rail)
        self.ks, self.kc = _disjoint_dual_weight(d_rail, d_rail)
        self.vs, self.vc = _disjoint_dual_weight(d_rail, d_rail)
        self.os, self.oc = _disjoint_dual_weight(d_rail, d_rail)

        self.ups, self.upc = _disjoint_dual_weight(d_rail, d_ff)
        self.b_inh = nn.Parameter(torch.full((d_ff,), float(b_inh_init)))
        if mlp_variant == 'clean_swiglu':
            self.gates, self.gatec = _disjoint_dual_weight(d_rail, d_ff)
            self.register_buffer('zero_b', torch.zeros(d_ff), persistent=False)

        if mlp_mode == 'unipolar':
            self.w_down = _sparse_pos_weight(d_ff, d_rail, density=self.down_density)
        elif mlp_mode == 'sparse_bipolar':
            self.downs, self.downc = _sparse_dual_weight(d_ff, d_rail, density=self.down_density)
        else:
            self.downs, self.downc = _disjoint_dual_weight(d_ff, d_rail)

        self.att_gate = nn.Parameter(torch.full((d_rail,), 0.50))
        self.mlp_gate = nn.Parameter(torch.full((d_rail,), 0.35))

    @torch.no_grad()
    def _norm_pair_(self, ws: torch.Tensor, wc: torch.Tensor) -> None:
        ws.clamp_(min=0.0)
        wc.clamp_(min=0.0)
        cn = torch.sqrt(ws.square().sum(0, keepdim=True) + wc.square().sum(0, keepdim=True)).clamp_min(1e-8)
        ws.div_(cn)
        wc.div_(cn)

    @torch.no_grad()
    def constrain(self) -> None:
        self._norm_pair_(self.qs, self.qc)
        self._norm_pair_(self.ks, self.kc)
        self._norm_pair_(self.vs, self.vc)
        self._norm_pair_(self.os, self.oc)
        self._norm_pair_(self.ups, self.upc)
        if self.mlp_variant == 'clean_swiglu':
            self._norm_pair_(self.gates, self.gatec)
        if self.mlp_mode == 'unipolar':
            self.w_down.clamp_(min=0.0)
            self.w_down.div_(self.w_down.norm(dim=0, keepdim=True).clamp_min(1e-8))
        else:
            self._norm_pair_(self.downs, self.downc)
        self.b_inh.clamp_(self.b_inh_min, 4.0)
        self.att_gate.clamp_(self.att_gate_min, self.gate_max)
        self.mlp_gate.clamp_(self.mlp_gate_min, self.gate_max)

    def forward(self, xp: torch.Tensor, xn: torch.Tensor,
                cos_p: torch.Tensor, cos_n: torch.Tensor,
                sin_p: torch.Tensor, sin_n: torch.Tensor,
                layer_scale: float = 1.0, mlp_mask: torch.Tensor | None = None):
        b, t, dr = xp.shape

        def split(y):
            return y.view(b, t, self.heads, self.head_dim).transpose(1, 2)

        def merge(y):
            return y.transpose(1, 2).reshape(b, t, dr)

        x_both = torch.cat([xp, xn], dim=0)
        ws_qkv = torch.cat([self.qs, self.ks, self.vs], dim=1)
        wc_qkv = torch.cat([self.qc, self.kc, self.vc], dim=1)
        ps_p, ps_n = (x_both @ ws_qkv).split(b, dim=0)
        pc_p, pc_n = (x_both @ wc_qkv).split(b, dim=0)
        qp_raw, kp_raw, vp = (ps_p + pc_n).split(dr, dim=-1)
        qn_raw, kn_raw, vn = (ps_n + pc_p).split(dr, dim=-1)

        qp_c, qn_c = boltz_cmr_op(qp_raw, qn_raw, self.cmr_gamma, 8.0, use_triton=self.use_triton)
        kp_c, kn_c = boltz_cmr_op(kp_raw, kn_raw, self.cmr_gamma, 8.0, use_triton=self.use_triton)
        qp_u, qn_u = _joint_unit(split(qp_c), split(qn_c))
        kp_u, kn_u = _joint_unit(split(kp_c), split(kn_c))
        qp_r, qn_r = apply_pos_rope(qp_u, qn_u, cos_p, cos_n, sin_p, sin_n)
        kp_r, kn_r = apply_pos_rope(kp_u, kn_u, cos_p, cos_n, sin_p, sin_n)

        mp_h, mn_h = flash_exp_ratio_attn_op(
            qp_r, qn_r, kp_r, kn_r, split(vp), split(vn),
            scale=self.attn_scale, use_triton=self.use_triton,
        )
        mp, mn = merge(mp_h), merge(mn_h)
        m_both = torch.cat([mp, mn], dim=0)
        os_all, oc_all = (m_both @ torch.cat([self.os, self.oc], dim=1)).split(dr, dim=-1)
        os_p, os_n = os_all.split(b, dim=0)
        oc_p, oc_n = oc_all.split(b, dim=0)
        att_p, att_n = boltz_cmr_op(os_p + oc_n, os_n + oc_p, self.cmr_gamma, 8.0, use_triton=self.use_triton)
        att_p, att_n = _joint_rms(att_p, att_n)

        sc = float(layer_scale)
        up, un = boltz_cmr_op(
            xp + (self.att_gate * sc) * att_p,
            xn + (self.att_gate * sc) * att_n,
            self.cmr_gamma, 8.0, use_triton=self.use_triton,
        )
        up, un = _joint_rms(up, un)

        u_both = torch.cat([up, un], dim=0)
        if self.mlp_variant == 'clean_swiglu':
            w_s = torch.cat([self.gates, self.ups], dim=1)
            w_c = torch.cat([self.gatec, self.upc], dim=1)
            zs_pair = (u_both @ w_s).split(self.d_ff, dim=-1)
            gs_p, gs_n = zs_pair[0].split(b, dim=0)
            us_p, us_n = zs_pair[1].split(b, dim=0)
            zc_pair = (u_both @ w_c).split(self.d_ff, dim=-1)
            gc_p, gc_n = zc_pair[0].split(b, dim=0)
            uc_p, uc_n = zc_pair[1].split(b, dim=0)
            ge, gi = gs_p + gc_n, gs_n + gc_p
            ze, zi = us_p + uc_n, us_n + uc_p
            g_act = boltz_mlp_act_op(ge, gi, self.b_inh, self.mlp_gamma, 8.0, use_triton=self.use_triton)
            u_act = boltz_mlp_act_op(ze, zi, self.zero_b, 2.0, 8.0, use_triton=self.use_triton)
            h = g_act * u_act
        else:
            zs_all, zc_all = (u_both @ torch.cat([self.ups, self.upc], dim=1)).split(self.d_ff, dim=-1)
            zs_p, zs_n = zs_all.split(b, dim=0)
            zc_p, zc_n = zc_all.split(b, dim=0)
            ze, zi = zs_p + zc_n, zs_n + zc_p
            h = boltz_mlp_act_op(ze, zi, self.b_inh, self.mlp_gamma, 8.0, use_triton=self.use_triton)

        h_eff = h if mlp_mask is None else (h * mlp_mask)
        if self.mlp_mode == 'unipolar':
            mp2 = _pos_rms(h_eff @ self.w_down)
            yp, yn = boltz_cmr_op(
                up + (self.mlp_gate * sc) * mp2, un,
                self.cmr_gamma, 8.0, use_triton=self.use_triton,
            )
            yp, yn = _joint_rms(yp, yn)
        else:
            dp_raw, dn_raw = (h_eff @ torch.cat([self.downs, self.downc], dim=1)).split(dr, dim=-1)
            mp2, mn2 = boltz_cmr_op(dp_raw, dn_raw, self.cmr_gamma, 8.0, use_triton=self.use_triton)
            mp2, mn2 = _joint_rms(mp2, mn2)
            yp, yn = boltz_cmr_op(
                up + (self.mlp_gate * sc) * mp2,
                un + (self.mlp_gate * sc) * mn2,
                self.cmr_gamma, 8.0, use_triton=self.use_triton,
            )
            yp, yn = _joint_rms(yp, yn)
        return yp, yn, h


class CleanRailV2LM(nn.Module):
    """Strict zero-subtraction, zero-log CleanRail v2 LM for real-English scaling."""

    def __init__(self, kind: str, vocab: int, d_rail: int = 128, layers: int = 8,
                 heads: int = 4, d_ff: int = 512, max_seq: int = 512,
                 mlp_modes: tuple[str, ...] | None = None, mlp_mode: str = 'unipolar',
                 mlp_variant: str = 'boltz', read_eps: float = 0.5,
                 readout_mode: str = 'divisive', temp_init: float = 0.35,
                 attn_scale: float = 16.0, cmr_gamma: float = 4.0,
                 mlp_gamma: float = 6.0, bipolar_mlp_gamma: float = 7.5,
                 bipolar_b_inh_init: float = 0.45, bipolar_b_inh_min: float = 0.25,
                 down_density: float = 0.08, temp_max: float = 3.5,
                 att_gate_min: float = 0.20, mlp_gate_min: float = 0.15,
                 gate_max: float = 2.5, use_triton: bool = True):
        super().__init__()
        if readout_mode not in ('divisive', 'sym_ratio'):
            raise ValueError(f'Unknown readout_mode: {readout_mode}')
        if mlp_modes is None:
            modes = tuple(mlp_mode for _ in range(layers))
        else:
            modes = tuple(mlp_modes)
        self.kind = kind
        self.vocab = vocab
        self.d_rail = d_rail
        self.dim = 2 * d_rail
        self.d_model = self.dim
        self.heads = heads
        self.d_ff = d_ff
        self.max_seq = max_seq
        self.strict = True
        self.semi = False
        self.mlp_modes = modes
        self.mlp_mode = 'hybrid' if len(set(modes)) > 1 else modes[0]
        self.mlp_variant = mlp_variant
        self.read_eps = float(read_eps)
        self.readout_mode = readout_mode
        self.temp_max = float(temp_max)
        self.use_triton = bool(use_triton)

        self.emb_p, self.emb_n = _disjoint_dual_emb(vocab, d_rail)
        self.temperature = nn.Parameter(torch.full((), float(temp_init)))
        self.bias = nn.Parameter(torch.zeros(vocab))

        blocks = []
        for mode_i in modes:
            if mode_i == 'sparse_bipolar':
                blocks.append(CleanRailV2Block(
                    d_rail, heads, d_ff, mlp_mode=mode_i, mlp_variant=mlp_variant,
                    attn_scale=attn_scale, cmr_gamma=cmr_gamma, mlp_gamma=bipolar_mlp_gamma,
                    b_inh_init=bipolar_b_inh_init, b_inh_min=bipolar_b_inh_min,
                    down_density=down_density, att_gate_min=att_gate_min,
                    mlp_gate_min=mlp_gate_min, gate_max=gate_max, use_triton=use_triton,
                ))
            else:
                blocks.append(CleanRailV2Block(
                    d_rail, heads, d_ff, mlp_mode=mode_i, mlp_variant=mlp_variant,
                    attn_scale=attn_scale, cmr_gamma=cmr_gamma, mlp_gamma=mlp_gamma,
                    b_inh_init=0.25, b_inh_min=0.0,
                    down_density=down_density, att_gate_min=att_gate_min,
                    mlp_gate_min=mlp_gate_min, gate_max=gate_max, use_triton=use_triton,
                ))
        self.layers = nn.ModuleList(blocks)

        cp, cn, sp, sn = pos_rope_tables(max_seq, d_rail // heads)
        self.register_buffer('cos_p', cp, persistent=False)
        self.register_buffer('cos_n', cn, persistent=False)
        self.register_buffer('sin_p', sp, persistent=False)
        self.register_buffer('sin_n', sn, persistent=False)
        self.constrain()

    @torch.no_grad()
    def constrain(self) -> None:
        self.emb_p.clamp_(min=0.0)
        self.emb_n.clamp_(min=0.0)
        rn = torch.sqrt(self.emb_p.square().sum(1, keepdim=True) + self.emb_n.square().sum(1, keepdim=True)).clamp_min(1e-8)
        self.emb_p.div_(rn)
        self.emb_n.div_(rn)
        self.temperature.clamp_(0.25, self.temp_max)
        self.bias.clamp_(min=0.0)
        for layer in self.layers:
            layer.constrain()

    def encode_partial(self, ids: torch.Tensor, active_layers: int | None = None,
                       layer_scales: list[float] | None = None,
                       mlp_masks: dict[int, torch.Tensor] | None = None,
                       return_h: bool = False,
                       skip_scales: list[float] | None = None):
        n_act = len(self.layers) if active_layers is None else int(active_layers)
        xp, xn = _joint_rms(self.emb_p[ids], self.emb_n[ids])
        states, hs = [], []
        for i in range(n_act):
            ls = 1.0 if layer_scales is None else float(layer_scales[i])
            sw = 0.0 if skip_scales is None else float(skip_scales[i])
            mk = None if mlp_masks is None else mlp_masks.get(i)
            yp, yn, h = self.layers[i](
                xp, xn, self.cos_p, self.cos_n, self.sin_p, self.sin_n,
                layer_scale=ls, mlp_mask=mk,
            )
            if sw > 0.0:
                xp, xn = _joint_rms(sw * xp + ls * yp, sw * xn + ls * yn)
            else:
                xp, xn = yp, yn
            states.append(torch.cat([xp, xn], dim=-1))
            if return_h:
                hs.append(h)
        return (states, hs) if return_h else states

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        sf = state.float()
        sp, sn = _joint_unit(sf[..., :self.d_rail], sf[..., self.d_rail:])
        if state.dtype in (torch.bfloat16, torch.float16) and state.is_cuda:
            dt = state.dtype
            s_cat = torch.cat([sp.to(dt), sn.to(dt)], dim=-1)
            ep_b = self.emb_p.to(dt)
            en_b = self.emb_n.to(dt)
            agree = F.linear(s_cat, torch.cat([ep_b, en_b], dim=-1)).float()
            oppose = F.linear(s_cat, torch.cat([en_b, ep_b], dim=-1)).float()
        else:
            ep = self.emb_p.float()
            en = self.emb_n.float()
            agree = sp @ ep.T + sn @ en.T
            oppose = sp @ en.T + sn @ ep.T
        if self.readout_mode == 'sym_ratio':
            ratio = (self.read_eps + agree) / (self.read_eps + oppose)
        else:
            ratio = agree / (self.read_eps + oppose)
        return (18.0 * self.temperature.float()) * ratio + self.bias.float()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode_partial(ids)[-1])


# ---------------------------------------------------------------------------
# Strict Nonnegativity Audit & Progressive Layer Growth
# ---------------------------------------------------------------------------

def assert_strict_v2_nonneg(net: nn.Module) -> None:
    if getattr(net, 'strict', False):
        for name, param in net.named_parameters():
            if float(param.detach().min()) < 0.0:
                raise AssertionError(f'Negative parameter in strict CleanRailV2: {name} min={float(param.detach().min())}')
    elif getattr(net, 'semi', False):
        for i, layer in enumerate(net.layers):
            if float(layer.w_down.detach().min()) < 0.0:
                raise AssertionError(f'Negative w_down in semi layer {i}')
            if float(layer.down_scale.detach().min()) < 0.0:
                raise AssertionError(f'Negative down_scale in semi layer {i}')


@torch.no_grad()
def grow_layers_v2_(net: nn.Module, old_n: int, new_n: int) -> None:
    """Near-function-preserving cross-mode progressive layer growth."""
    if new_n <= old_n:
        return
    src_idx = old_n - 1
    for dst_idx in range(old_n, new_n):
        src = net.layers[src_idx]
        dst = net.layers[dst_idx]
        if isinstance(dst, CleanRailV2Block):
            dst.qs.copy_(src.qs); dst.qc.copy_(src.qc)
            dst.ks.copy_(src.ks); dst.kc.copy_(src.kc)
            dst.vs.copy_(src.vs); dst.vc.copy_(src.vc)
            dst.os.copy_(src.os); dst.oc.copy_(src.oc)
            dst.ups.copy_(src.ups); dst.upc.copy_(src.upc)
            if dst.mlp_variant == 'clean_swiglu':
                dst.gates.copy_(src.gates); dst.gatec.copy_(src.gatec)
            dst.b_inh.copy_(src.b_inh.clamp(dst.b_inh_min, 4.0))
            if src.mlp_mode == dst.mlp_mode:
                if dst.mlp_mode == 'unipolar':
                    dst.w_down.copy_(src.w_down)
                else:
                    dst.downs.copy_(src.downs); dst.downc.copy_(src.downc)
            elif src.mlp_mode == 'unipolar' and dst.mlp_mode in ('bipolar', 'sparse_bipolar'):
                dst.downs.copy_(src.w_down)
                dst.downc.zero_()
            elif dst.mlp_mode == 'unipolar' and src.mlp_mode in ('bipolar', 'sparse_bipolar'):
                dst.w_down.copy_(src.downs)
            dst.att_gate.copy_(src.att_gate)
            dst.mlp_gate.copy_(src.mlp_gate)
            dst.constrain()
        else:
            dst.load_state_dict(src.state_dict())
            if hasattr(dst, 'constrain'):
                dst.constrain()


# ---------------------------------------------------------------------------
# Matched Model Presets (15M / 50M / 125M)
# ---------------------------------------------------------------------------

TIERS = {
    '15m':  dict(d_model=256, layers=8,  heads=4,  dff_swiglu=688,  dff_topk=1024, dff_cr_b=1472, dff_cr_sb=1472, dff_cr_c=960),
    '50m':  dict(d_model=512, layers=12, heads=8,  dff_swiglu=1376, dff_topk=2048, dff_cr_b=2944, dff_cr_sb=2560, dff_cr_c=1856),
    '125m': dict(d_model=768, layers=12, heads=12, dff_swiglu=2048, dff_topk=3072, dff_cr_b=4096, dff_cr_sb=3584, dff_cr_c=2816),
}

FAMILIES = (
    'swiglu',
    'topk',
    'semi_swiglu',
    'signed_relu',
    'cleanrail2_hybrid_boltz',
    'cleanrail2_hybrid_cswiglu',
    'cleanrail2_sbipolar_boltz',
    'cleanrail2_sbipolar_cswiglu',
    'cleanrail2_unipolar_boltz',
)

T11_ARMS = tuple(f't11_{fam}_{tier}' for tier in TIERS for fam in FAMILIES)

_V24A_CFG = dict(
    readout_mode='sym_ratio',
    read_eps=1.0,
    temp_init=0.65,
    temp_max=8.0,
    attn_scale=24.0,
    att_gate_min=0.02,
    mlp_gate_min=0.02,
    gate_max=6.0,
)

CR_PRESETS = {
    '': {},
    'v22': {},
    'v24a': dict(_V24A_CFG),
    'v24b': {
        **_V24A_CFG,
        'bipolar_mlp_gamma': 6.0,
        'bipolar_b_inh_init': 0.25,
        'bipolar_b_inh_min': 0.10,
    },
    'v24c': dict(
        readout_mode='sym_ratio',
        read_eps=1.0,
        temp_init=0.65,
        temp_max=8.0,
        attn_scale=24.0,
        att_gate_min=0.20,
        mlp_gate_min=0.15,
        gate_max=6.0,
    ),
    'v24d': dict(
        readout_mode='divisive',
        read_eps=0.5,
        temp_init=0.50,
        temp_max=8.0,
        attn_scale=24.0,
        att_gate_min=0.20,
        mlp_gate_min=0.15,
        gate_max=6.0,
    ),
    'v25a': dict(
        readout_mode='sym_ratio',
        read_eps=1.0,
        temp_init=0.65,
        temp_max=8.0,
        attn_scale=24.0,
        att_gate_min=0.20,
        mlp_gate_min=0.15,
        gate_max=12.0,
    ),
}


def build_t11_model(arm: str, seed: int = 101, vocab: int = 32768,
                    max_seq: int = 512, use_triton: bool = True,
                    cr_cfg: dict | None = None) -> tuple[nn.Module, dict]:
    if not arm.startswith('t11_'):
        raise ValueError(f'Unknown Track 11 arm: {arm}')
    parts = arm[4:].rsplit('_', 1)
    if len(parts) != 2 or parts[1] not in TIERS or parts[0] not in FAMILIES:
        raise ValueError(f'Unknown Track 11 arm: {arm}')
    fam, tier = parts
    cfg = TIERS[tier]
    d_model = cfg['d_model']
    layers = cfg['layers']
    heads = cfg['heads']
    d_rail = d_model // 2
    half = layers // 2
    extra = dict(cr_cfg or {})

    torch.manual_seed(seed)
    if fam == 'swiglu':
        net = SwiGLULM(arm, vocab, d_model=d_model, layers=layers, heads=heads,
                       d_ff=cfg['dff_swiglu'], max_seq=max_seq)
    elif fam == 'topk':
        net = TopKSparseLM(arm, vocab, d_model=d_model, layers=layers, heads=heads,
                           d_ff=cfg['dff_topk'], max_seq=max_seq)
    elif fam in ('semi_swiglu', 'signed_relu'):
        # Match initialization and normalization. Only Semi projects negative weights to zero.
        net = SemiSwiGLULM(arm, vocab, d_model=d_model, layers=layers, heads=heads,
                           d_ff=cfg['dff_swiglu'], max_seq=max_seq,
                           nonnegative_down=(fam == 'semi_swiglu'))
    elif fam == 'cleanrail2_hybrid_boltz':
        net = CleanRailV2LM(arm, vocab, d_rail=d_rail, layers=layers, heads=heads,
                            d_ff=cfg['dff_cr_b'], max_seq=max_seq,
                            mlp_modes=('unipolar',) * half + ('sparse_bipolar',) * (layers - half),
                            mlp_variant='boltz', use_triton=use_triton, **extra)
    elif fam == 'cleanrail2_hybrid_cswiglu':
        net = CleanRailV2LM(arm, vocab, d_rail=d_rail, layers=layers, heads=heads,
                            d_ff=cfg['dff_cr_c'], max_seq=max_seq,
                            mlp_modes=('unipolar',) * half + ('sparse_bipolar',) * (layers - half),
                            mlp_variant='clean_swiglu', use_triton=use_triton, **extra)
    elif fam == 'cleanrail2_sbipolar_boltz':
        net = CleanRailV2LM(arm, vocab, d_rail=d_rail, layers=layers, heads=heads,
                            d_ff=cfg['dff_cr_sb'], max_seq=max_seq,
                            mlp_mode='sparse_bipolar', mlp_variant='boltz', use_triton=use_triton, **extra)
    elif fam == 'cleanrail2_sbipolar_cswiglu':
        net = CleanRailV2LM(arm, vocab, d_rail=d_rail, layers=layers, heads=heads,
                            d_ff=cfg['dff_cr_c'], max_seq=max_seq,
                            mlp_mode='sparse_bipolar', mlp_variant='clean_swiglu', use_triton=use_triton, **extra)
    elif fam == 'cleanrail2_unipolar_boltz':
        net = CleanRailV2LM(arm, vocab, d_rail=d_rail, layers=layers, heads=heads,
                            d_ff=cfg['dff_cr_b'], max_seq=max_seq,
                            mlp_mode='unipolar', mlp_variant='boltz', use_triton=use_triton, **extra)
    else:
        raise ValueError(fam)

    params = sum(p.numel() for p in net.parameters())
    meta = dict(
        arm=arm, family=fam, tier=tier, seed=seed, vocab=vocab, max_seq=max_seq,
        d_model=d_model, d_rail=d_rail, layers=layers, heads=heads,
        d_ff=net.d_ff, parameters=params,
        strict=bool(getattr(net, 'strict', False)),
        semi=bool(getattr(net, 'semi', False)),
        mlp_mode=getattr(net, 'mlp_mode', fam),
        mlp_variant=getattr(net, 'mlp_variant', fam),
        readout_mode=getattr(net, 'readout_mode', fam),
    )
    if extra:
        meta['cr_cfg'] = extra
    return net, meta
