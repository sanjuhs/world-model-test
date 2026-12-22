"""Matched tiny CPU next-token pretraining comparison on curriculum stage 1.

Compares parameter-matched 2-layer, width-48 causal Transformers:
  - signed : Unconstrained Pre-RMSNorm ReLU control.
  - A_raw  : Old strictly nonnegative formulation (PGD clamp >= 0, free tau >= 0, AdamW wd=0.01).
  - A_stab : Stabilized A (ONS-Convex: Jacobian-matched softplus weights, unit-RMS positive
             RMSNorm & embeddings, row-L2-normalized nonnegative Q/K/V/O + positive temp kappa_h,
             Positive Convex-RMS Residual (1-g)*rms_unit(x) + g*rms_unit(sublayer), scale-coupled
             cosine thresholds tau_j = rho_j * sqrt(d) * ||w_j * gamma||_2, anti-silence margin).
  - B_div  : Nonnegative Group Divisive Competition (same ONS-Convex nonnegative backbone as A_stab,
             MLP replaces thresholds with power-weighted group divisive competition, zero subtractions).
  - C_raw  : Old completely positive formulation (PGD clamp >= 0, CP QK/VO/MLP, free tau >= 0).
  - C_stab : Stabilized C (same ONS-Convex framework preserving exact CP operators B_qk B_qk^T,
             B_vo B_vo^T, and active-support MLP Jacobian B_S B_S^T in CP_d).

All runs consume the exact same first slice of corpus_v1 stage 1 training and evaluate on the
entire separate stage 1 validation split with intact questions and zero test contamination.
"""
from __future__ import annotations

import os

# Enforce 2-thread CPU cap before importing numpy/torch.
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Make positive-nn-experiments importable read-only for curriculum.loader
EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from curriculum.loader import BOS, DATA, EOS, IGNORE, PAD, batches, windows

OUT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Helpers: seeding, softplus inverse, non-negative initialization
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    """Numerically stable inverse of F.softplus(x) = log(1 + exp(x)) for y > 0."""
    y_safe = y.clamp(min=1e-6)
    return torch.where(
        y_safe > 20.0,
        y_safe,
        torch.log(torch.expm1(y_safe).clamp(min=1e-12)),
    )


def _init_nonneg_raw_(tensor: torch.Tensor, fan_in: int, scale: float = 1.0, sparsity: float = 0.35) -> None:
    """Exact copy of experiments/models.py _init_nonneg_ for faithful A_raw/C_raw reproduction."""
    with torch.no_grad():
        mean_val = scale / max(1, fan_in)
        tensor.uniform_(0.0, 2.0 * mean_val)
        if sparsity > 0.0:
            mask = (torch.rand_like(tensor) > sparsity).to(tensor.dtype)
            tensor.mul_(mask / max(1e-6, 1.0 - sparsity))


def _init_sparse_positive_logits_(
    param: torch.Tensor,
    scale_s0: float,
    sigma_theta: float = 0.05,
    sparsity: float = 0.65,
    bg_ratio: float = 0.03,
    active_low: float = 0.5,
    active_high: float = 1.5,
) -> None:
    """Initialize unconstrained logits Theta so that s0 * softplus(Theta / sigma_theta)
    forms a high-contrast sparse positive matrix (avoiding uniform positive averaging collapse).
    """
    with torch.no_grad():
        active = (torch.rand_like(param) > sparsity).to(param.dtype)
        active_vals = torch.empty_like(param).uniform_(active_low, active_high)
        y = active * active_vals + (1.0 - active) * bg_ratio  # target softplus output (dimensionless)
        param.copy_(sigma_theta * _inv_softplus(y))


def _pos_softplus(theta: torch.Tensor, scale_s0: float = 1.0, sigma_theta: float = 0.05) -> torch.Tensor:
    return scale_s0 * F.softplus(theta / sigma_theta)


def _row_norm_pos(theta: torch.Tensor, target_row_norm: float, sigma_theta: float = 0.05, eps: float = 1e-6) -> torch.Tensor:
    """Strictly positive matrix whose rows have exact L2 norm `target_row_norm`."""
    w = F.softplus(theta / sigma_theta)
    norms = w.norm(dim=-1, keepdim=True).clamp(min=eps)
    return w * (target_row_norm / norms)


def _col_norm_pos(theta: torch.Tensor, target_col_norm: float, sigma_theta: float = 0.05, eps: float = 1e-6) -> torch.Tensor:
    """Strictly positive matrix whose columns have exact L2 norm `target_col_norm`."""
    w = F.softplus(theta / sigma_theta)
    norms = w.norm(dim=0, keepdim=True).clamp(min=eps)
    return w * (target_col_norm / norms)


def _fro_norm_pos(theta: torch.Tensor, target_fro_norm: float, sigma_theta: float = 0.05, eps: float = 1e-6) -> torch.Tensor:
    """Strictly positive matrix whose Frobenius norm is exactly `target_fro_norm`."""
    w = F.softplus(theta / sigma_theta)
    norm = w.norm().clamp(min=eps)
    return w * (target_fro_norm / norm)


def _rms_unit(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Strictly positive scalar RMS normalization preserving sign and nonnegative orthant."""
    return v / torch.sqrt(v.pow(2).mean(dim=-1, keepdim=True) + eps)


# ---------------------------------------------------------------------------
# Model Configuration & Architecture
# ---------------------------------------------------------------------------

ALL_VARIANTS = ("signed", "A_raw", "A_stab", "B_div", "C_raw", "C_stab")


@dataclass
class TinyConfig:
    vocab_size: int = 4096
    max_seq_len: int = 128
    d_model: int = 48
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int = 96
    cp_rank: int = 96
    div_group_size: int = 4
    div_power: int = 3
    variant: str = "signed"
    sigma_theta: float = 0.02
    sigma_scalar: float = 0.5
    sigma_logit_scale: float = 0.05
    rho_min: float = 0.10
    rho_max: float = 0.88
    homeo_coef: float = 0.50
    homeo_lo_q: float = 0.15
    homeo_hi_q: float = 0.85
    homeo_margin: float = 0.02

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def make_variant_config(variant: str, d_model: int = 48, n_layers: int = 2, n_heads: int = 4, d_ff: int = 96, homeo_coef: float = 0.50) -> TinyConfig:
    if variant in ("C_raw", "C_stab"):
        # Exact linear parameter match:
        # Standard block: 4*d^2 + 2*d*d_ff = 4*2304 + 2*48*96 = 18,432
        # CP block: d^2 + d*(2*d) + d*(2*d_ff + d) = 2304 + 4608 + 11520 = 18,432
        return TinyConfig(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=2 * d_ff + d_model,
            cp_rank=2 * d_model,
            variant=variant,
            homeo_coef=homeo_coef,
        )
    return TinyConfig(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        cp_rank=d_model,
        variant=variant,
        homeo_coef=homeo_coef,
    )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, mode: str = "signed", sigma_scalar: float = 0.5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.mode = mode  # "signed", "pgd_pos", "unit_rms_pos"
        self.sigma_scalar = sigma_scalar
        if mode == "unit_rms_pos":
            # Strictly positive weights normalized to exact unit RMS so norm1 cannot globally
            # collapse to 0.05 and crush Q@K^T by 400x.
            init_raw = sigma_scalar * _inv_softplus(torch.full((dim,), 0.95))
            self.raw_weight = nn.Parameter(init_raw)
        else:
            self.weight = nn.Parameter(torch.ones(dim))

    def effective_weight(self) -> torch.Tensor:
        if self.mode == "unit_rms_pos":
            g = 0.05 + F.softplus(self.raw_weight / self.sigma_scalar)
            rms_g = torch.sqrt(g.pow(2).mean() + self.eps)
            return g / rms_g
        return self.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.effective_weight()

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        if self.mode == "pgd_pos":
            self.weight.data.clamp_(min=0.05)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.variant = cfg.variant
        self.sigma = cfg.sigma_theta
        self.sigma_s = cfg.sigma_scalar
        self.qk_row_norm = 1.5 / math.sqrt(cfg.d_model)
        self.vo_row_norm = 1.5 / math.sqrt(cfg.d_model)
        # Calibrated CP VO Frobenius norm so (mixed @ B_vo) @ B_vo^T has O(1) RMS matching A_stab
        self.cp_vo_fro = 0.28 * math.sqrt(cfg.d_model)

        if self.variant == "signed":
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                nn.init.normal_(proj.weight, mean=0.0, std=0.02)

        elif self.variant == "A_raw":
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                _init_nonneg_raw_(proj.weight, cfg.d_model, scale=1.1, sparsity=0.4)

        elif self.variant == "C_raw":
            self.qk_factor = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.vo_factor = nn.Parameter(torch.empty(cfg.d_model, cfg.cp_rank))
            _init_nonneg_raw_(self.qk_factor.weight, cfg.d_model, scale=1.2, sparsity=0.4)
            _init_nonneg_raw_(
                self.vo_factor,
                max(1, int(math.sqrt(cfg.d_model * cfg.cp_rank))),
                scale=0.9,
                sparsity=0.4,
            )

        elif self.variant in ("A_stab", "B_div"):
            self.q_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.d_model))
            self.k_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.d_model))
            self.v_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.d_model))
            self.o_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.d_model))
            for raw in (self.q_raw, self.k_raw):
                _init_sparse_positive_logits_(raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.75)
            for raw in (self.v_raw, self.o_raw):
                _init_sparse_positive_logits_(raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.65)
            # Positive per-head inverse temperature kappa_h = 0.5 + softplus(raw / sigma_s), init ~ 4.0
            self.kappa_raw = nn.Parameter(self.sigma_s * _inv_softplus(torch.full((cfg.n_heads,), 3.5)))

        elif self.variant == "C_stab":
            self.qk_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.d_model))  # (in=d, out=d)
            self.vo_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.cp_rank))
            _init_sparse_positive_logits_(self.qk_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.75)
            _init_sparse_positive_logits_(self.vo_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.65)
            # Positive per-head inverse temperature kappa_h = 0.5 + softplus(raw / sigma_s), init ~ 4.0
            self.kappa_raw = nn.Parameter(self.sigma_s * _inv_softplus(torch.full((cfg.n_heads,), 3.5)))

        else:
            raise ValueError(f"Unknown variant: {self.variant}")

    def effective_weights(self) -> Dict[str, torch.Tensor]:
        if self.variant in ("signed", "A_raw"):
            return {
                "q": self.q_proj.weight,
                "k": self.k_proj.weight,
                "v": self.v_proj.weight,
                "o": self.o_proj.weight,
            }
        if self.variant == "C_raw":
            return {
                "qk": self.qk_factor.weight.transpose(0, 1),  # (d, d) as B_qk
                "vo": self.vo_factor,                         # (d, cp_rank) as B_vo
            }
        if self.variant in ("A_stab", "B_div"):
            return {
                "q": _row_norm_pos(self.q_raw, self.qk_row_norm, self.sigma),
                "k": _row_norm_pos(self.k_raw, self.qk_row_norm, self.sigma),
                "v": _row_norm_pos(self.v_raw, self.vo_row_norm, self.sigma),
                "o": _row_norm_pos(self.o_raw, self.vo_row_norm, self.sigma),
                "kappa": 0.5 + F.softplus(self.kappa_raw / self.sigma_s),
            }
        # C_stab
        return {
            "qk": _col_norm_pos(self.qk_raw, self.qk_row_norm, self.sigma),
            "vo": _fro_norm_pos(self.vo_raw, self.cp_vo_fro, self.sigma),
            "kappa": 0.5 + F.softplus(self.kappa_raw / self.sigma_s),
        }

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        w = self.effective_weights()

        if self.variant in ("C_raw", "C_stab"):
            b_qk = w["qk"]  # (d, d)
            b_vo = w["vo"]  # (d, cp_rank)
            qk = torch.matmul(x, b_qk).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(qk, qk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if "kappa" in w:
                scores = scores * w["kappa"].view(1, self.n_heads, 1, 1)
            scores = scores.masked_fill(causal_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1)

            v = x.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            mixed = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
            out = torch.matmul(torch.matmul(mixed, b_vo), b_vo.transpose(0, 1))
            return out, attn

        q = F.linear(x, w["q"]).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.linear(x, w["k"]).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = F.linear(x, w["v"]).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if "kappa" in w:
            scores = scores * w["kappa"].view(1, self.n_heads, 1, 1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        mixed = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        out = F.linear(mixed, w["o"])
        return out, attn

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        if self.variant == "A_raw":
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                proj.weight.data.clamp_(min=0.0)
        elif self.variant == "C_raw":
            self.qk_factor.weight.data.clamp_(min=0.0)
            self.vo_factor.data.clamp_(min=0.0)


class ConstrainedMLP(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.variant = cfg.variant
        self.sigma = cfg.sigma_theta
        self.sigma_s = cfg.sigma_scalar
        self.d_model = cfg.d_model
        self.d_ff = cfg.d_ff
        self.row_norm = 1.0 / math.sqrt(cfg.d_model)
        self.down_scale = 8.0 / cfg.d_ff
        # Calibrated CP MLP column norm so ReLU(u @ B - tau) @ B^T has O(1) RMS
        self.cp_col_scale = math.pow(cfg.d_model * cfg.d_ff * 0.06, -0.25)

        if self.variant == "signed":
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=True)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            nn.init.normal_(self.up_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.up_proj.bias)
            nn.init.normal_(self.down_proj.weight, mean=0.0, std=0.02)

        elif self.variant == "A_raw":
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
            _init_nonneg_raw_(self.up_proj.weight, cfg.d_model, scale=1.1, sparsity=0.45)
            _init_nonneg_raw_(self.down_proj.weight, cfg.d_ff, scale=1.2, sparsity=0.45)
            self.tau = nn.Parameter(torch.empty(cfg.d_ff).uniform_(0.45, 0.95))

        elif self.variant == "C_raw":
            self.B = nn.Parameter(torch.empty(cfg.d_model, cfg.d_ff))
            eff_fan = max(1, int(math.sqrt(cfg.d_model * cfg.d_ff * 0.45)))
            _init_nonneg_raw_(self.B, eff_fan, scale=1.0, sparsity=0.45)
            expected_pre = cfg.d_model * (1.0 / eff_fan)
            self.tau = nn.Parameter(torch.empty(cfg.d_ff).uniform_(0.45 * expected_pre, 0.95 * expected_pre))

        elif self.variant == "A_stab":
            self.up_raw = nn.Parameter(torch.empty(cfg.d_ff, cfg.d_model))
            self.down_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.d_ff))
            _init_sparse_positive_logits_(self.up_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.65)
            _init_sparse_positive_logits_(self.down_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.65)
            # Cosine threshold fraction rho in (rho_min, rho_max), initialized ~ 0.42..0.55
            init_rho = torch.empty(cfg.d_ff).uniform_(0.42, 0.55)
            p = ((init_rho - cfg.rho_min) / (cfg.rho_max - cfg.rho_min)).clamp(0.05, 0.95)
            self.alpha_raw = nn.Parameter(self.sigma * torch.log(p / (1.0 - p)))

        elif self.variant == "B_div":
            assert cfg.d_ff % cfg.div_group_size == 0
            self.n_groups = cfg.d_ff // cfg.div_group_size
            self.group_size = cfg.div_group_size
            self.up_raw = nn.Parameter(torch.empty(cfg.d_ff, cfg.d_model))
            self.down_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.d_ff))
            _init_sparse_positive_logits_(self.up_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.65)
            _init_sparse_positive_logits_(self.down_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.65)
            # Positive per-group semi-saturation sigma_k = 1e-3 + 0.1 * softplus(raw / sigma_s), init ~ 0.05
            self.div_sigma_raw = nn.Parameter(self.sigma_s * _inv_softplus(torch.full((self.n_groups,), 0.49)))

        elif self.variant == "C_stab":
            self.B_raw = nn.Parameter(torch.empty(cfg.d_model, cfg.d_ff))
            _init_sparse_positive_logits_(self.B_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.65)
            # Strictly positive column scale factor s_j = cp_col_scale * (0.25 + softplus(raw / sigma_s)), init ~ cp_col_scale
            self.col_gain_raw = nn.Parameter(self.sigma_s * _inv_softplus(torch.full((cfg.d_ff,), 0.75)))
            init_rho = torch.empty(cfg.d_ff).uniform_(0.42, 0.55)
            p = ((init_rho - cfg.rho_min) / (cfg.rho_max - cfg.rho_min)).clamp(0.05, 0.95)
            self.alpha_raw = nn.Parameter(self.sigma * torch.log(p / (1.0 - p)))

        else:
            raise ValueError(f"Unknown variant: {self.variant}")

    def effective_weights(self, norm2_gamma: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.variant == "signed":
            return {"up": self.up_proj.weight, "bias": self.up_proj.bias, "down": self.down_proj.weight}
        if self.variant == "A_raw":
            return {"up": self.up_proj.weight, "down": self.down_proj.weight, "tau": self.tau}
        if self.variant == "C_raw":
            return {"B": self.B, "tau": self.tau}
        if self.variant == "A_stab":
            w_up = _row_norm_pos(self.up_raw, self.row_norm, self.sigma)  # (d_ff, d)
            w_down = _pos_softplus(self.down_raw, self.down_scale, self.sigma)  # (d, d_ff)
            rho = self.cfg.rho_min + (self.cfg.rho_max - self.cfg.rho_min) * torch.sigmoid(self.alpha_raw / self.sigma)
            # Exact Cauchy-Schwarz reachable bound: sqrt(d) * ||w_j * gamma||_2
            max_pre = math.sqrt(self.d_model) * (w_up * norm2_gamma.unsqueeze(0)).norm(dim=-1)
            tau = rho * max_pre
            return {"up": w_up, "down": w_down, "tau": tau, "rho": rho, "max_pre": max_pre}
        if self.variant == "B_div":
            w_up = _row_norm_pos(self.up_raw, self.row_norm, self.sigma)
            w_down = _pos_softplus(self.down_raw, self.down_scale, self.sigma)
            div_sigma = 1e-3 + 0.1 * F.softplus(self.div_sigma_raw / self.sigma_s)
            return {"up": w_up, "down": w_down, "div_sigma": div_sigma}
        # C_stab
        col_gains = self.cp_col_scale * (0.25 + F.softplus(self.col_gain_raw / self.sigma_s))  # (d_ff,)
        b_unit = _col_norm_pos(self.B_raw, 1.0, self.sigma)  # (d, d_ff)
        b_mat = b_unit * col_gains.unsqueeze(0)  # strictly > 0
        rho = self.cfg.rho_min + (self.cfg.rho_max - self.cfg.rho_min) * torch.sigmoid(self.alpha_raw / self.sigma)
        max_pre = math.sqrt(self.d_model) * (b_mat * norm2_gamma.unsqueeze(1)).norm(dim=0)
        tau = rho * max_pre
        return {"B": b_mat, "tau": tau, "rho": rho, "max_pre": max_pre}

    def forward(
        self,
        u: torch.Tensor,
        norm2_gamma: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (mlp_out, mlp_act, homeo_loss)."""
        w = self.effective_weights(norm2_gamma)
        homeo_loss = u.new_zeros(())

        if self.variant == "signed":
            h = F.relu(F.linear(u, w["up"], w["bias"]))
            out = F.linear(h, w["down"])
            return out, h, homeo_loss

        if self.variant == "A_raw":
            h = F.relu(F.linear(u, w["up"]) - w["tau"])
            out = F.linear(h, w["down"])
            return out, h, homeo_loss

        if self.variant == "C_raw":
            h = F.relu(torch.matmul(u, w["B"]) - w["tau"])
            out = torch.matmul(h, w["B"].transpose(0, 1))
            return out, h, homeo_loss

        if self.variant == "B_div":
            z = F.linear(u, w["up"])  # >= 0, shape (B, T, d_ff)
            bsz, seq_len, _ = z.shape
            z_g = z.view(bsz, seq_len, self.n_groups, self.group_size)
            z_p = z_g.pow(self.cfg.div_power)
            denom = w["div_sigma"].view(1, 1, self.n_groups, 1) + z_p.sum(dim=-1, keepdim=True)
            h_g = z_g * (z_p / denom)
            h = h_g.view(bsz, seq_len, self.d_ff)
            out = F.linear(h, w["down"])
            return out, h, homeo_loss

        # A_stab or C_stab
        if self.variant == "A_stab":
            pre = F.linear(u, w["up"])
            h = F.relu(pre - w["tau"])
            out = F.linear(h, w["down"])
        else:
            pre = torch.matmul(u, w["B"])
            h = F.relu(pre - w["tau"])
            out = torch.matmul(h, w["B"].transpose(0, 1))

        if self.training and self.cfg.homeo_coef > 0.0:
            with torch.no_grad():
                cos_align = pre.detach() / w["max_pre"].detach().clamp(min=1e-8)
                if valid_mask is not None and valid_mask.any():
                    flat_cos = cos_align[valid_mask]  # (N_valid, d_ff)
                else:
                    flat_cos = cos_align.reshape(-1, self.d_ff)
                q_hi = torch.quantile(flat_cos, self.cfg.homeo_hi_q, dim=0)
                q_lo = torch.quantile(flat_cos, self.cfg.homeo_lo_q, dim=0)
            rho = w["rho"]
            # Penalize only units threatening silence (< 15% firing) or linear saturation (> 85% firing)
            anti_silence = F.relu(rho - (q_hi - self.cfg.homeo_margin)).pow(2)
            anti_linear = F.relu((q_lo + self.cfg.homeo_margin) - rho).pow(2)
            homeo_loss = (anti_silence + 0.5 * anti_linear).mean()

        return out, h, homeo_loss

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        if self.variant == "A_raw":
            self.up_proj.weight.data.clamp_(min=0.0)
            self.down_proj.weight.data.clamp_(min=0.0)
            self.tau.data.clamp_(min=0.0)
        elif self.variant == "C_raw":
            self.B.data.clamp_(min=0.0)
            self.tau.data.clamp_(min=0.0)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.variant = cfg.variant
        self.sigma = cfg.sigma_theta
        self.sigma_s = cfg.sigma_scalar
        self.is_nonneg = cfg.variant != "signed"
        self.is_stabilized = cfg.variant in ("A_stab", "B_div", "C_stab")

        norm_mode = "signed" if not self.is_nonneg else ("unit_rms_pos" if self.is_stabilized else "pgd_pos")
        self.norm1 = RMSNorm(cfg.d_model, mode=norm_mode, sigma_scalar=self.sigma_s)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, mode=norm_mode, sigma_scalar=self.sigma_s)
        self.mlp = ConstrainedMLP(cfg)

        if self.is_stabilized:
            # Positive convex residual mixing gates g_a, g_m in (0, 1), initialized at 0.30
            # (logit = log(0.3/0.7) = -0.8473). Both (1-g) and g are strictly positive!
            init_g = torch.tensor(self.sigma_s * math.log(0.30 / 0.70))
            self.attn_scale_raw = nn.Parameter(init_g.clone())
            self.mlp_scale_raw = nn.Parameter(init_g.clone())
        else:
            init_scale = 1.0 / math.sqrt(max(1, cfg.n_layers))
            self.attn_scale = nn.Parameter(torch.tensor(init_scale))
            self.mlp_scale = nn.Parameter(torch.tensor(init_scale))

    def effective_scales(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_stabilized:
            return (
                torch.sigmoid(self.attn_scale_raw / self.sigma_s),
                torch.sigmoid(self.mlp_scale_raw / self.sigma_s),
            )
        return self.attn_scale, self.mlp_scale

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        x_in = x
        a_scale, m_scale = self.effective_scales()
        attn_out, attn_probs = self.attn(self.norm1(x))
        if self.is_stabilized:
            # Positive Convex-RMS Residual: prevents monotonic positive drift & zero-value BOS sinks
            x_in_ref = _rms_unit(x)
            x_mid = (1.0 - a_scale) * x_in_ref + a_scale * _rms_unit(attn_out)
            attn_delta = x_mid - x_in_ref
        else:
            x_in_ref = x
            attn_delta = a_scale * attn_out
            x_mid = x + attn_delta

        norm2_gamma = self.norm2.effective_weight()
        mlp_out, mlp_act, homeo_loss = self.mlp(self.norm2(x_mid), norm2_gamma, valid_mask=valid_mask)
        if self.is_stabilized:
            x_mid_ref = _rms_unit(x_mid)
            x_out = (1.0 - m_scale) * x_mid_ref + m_scale * _rms_unit(mlp_out)
            mlp_delta = x_out - x_mid_ref
        else:
            x_mid_ref = x_mid
            mlp_delta = m_scale * mlp_out
            x_out = x_mid + mlp_delta
        return {
            "x_in": x_in,
            "x_in_ref": x_in_ref,
            "x_mid": x_mid,
            "x_mid_ref": x_mid_ref,
            "x_out": x_out,
            "attn_out": attn_out,
            "attn_delta": attn_delta,
            "mlp_out": mlp_out,
            "mlp_delta": mlp_delta,
            "mlp_act": mlp_act,
            "attn_probs": attn_probs,
            "homeo_loss": homeo_loss,
        }

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        self.norm1.enforce_constraints()
        self.norm2.enforce_constraints()
        self.attn.enforce_constraints()
        self.mlp.enforce_constraints()
        if self.variant in ("A_raw", "C_raw"):
            self.attn_scale.data.clamp_(min=0.0)
            self.mlp_scale.data.clamp_(min=0.0)


class TinyConstrainedLM(nn.Module):
    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.variant = cfg.variant
        self.sigma = cfg.sigma_theta
        self.sigma_s = cfg.sigma_scalar
        self.sigma_ls = cfg.sigma_logit_scale
        self.is_nonneg = cfg.variant != "signed"
        self.is_stabilized = cfg.variant in ("A_stab", "B_div", "C_stab")
        self.tok_row_norm = math.sqrt(cfg.d_model)  # unit-RMS positive token embeddings (prevents bypass growth)
        self.pos_row_norm = 0.45 * math.sqrt(cfg.d_model)  # unit-calibrated positive positional embeddings
        self.head_scale = 2.0 / cfg.d_model

        if self.is_stabilized:
            self.tok_emb_raw = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
            self.pos_emb_raw = nn.Parameter(torch.empty(cfg.max_seq_len, cfg.d_model))
            self.lm_head_raw = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
            _init_sparse_positive_logits_(self.tok_emb_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.70)
            _init_sparse_positive_logits_(self.pos_emb_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.70)
            _init_sparse_positive_logits_(self.lm_head_raw, scale_s0=1.0, sigma_theta=self.sigma, sparsity=0.50)
            self.logit_scale_raw = nn.Parameter(self.sigma_ls * _inv_softplus(torch.tensor(0.9)))
        else:
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.logit_scale = nn.Parameter(torch.tensor(1.0))
            if self.is_nonneg:
                _init_nonneg_raw_(self.tok_emb.weight, 1, scale=0.8, sparsity=0.45)
                _init_nonneg_raw_(self.pos_emb.weight, 1, scale=0.25, sparsity=0.45)
                _init_nonneg_raw_(self.lm_head.weight, cfg.d_model, scale=2.0, sparsity=0.2)
            else:
                nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
                nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
                nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        norm_mode = "signed" if not self.is_nonneg else ("unit_rms_pos" if self.is_stabilized else "pgd_pos")
        self.final_norm = RMSNorm(cfg.d_model, mode=norm_mode, sigma_scalar=self.sigma_s)
        self.enforce_constraints()

    def effective_io(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_stabilized:
            tok_w = _row_norm_pos(self.tok_emb_raw, self.tok_row_norm, self.sigma)
            pos_w = _row_norm_pos(self.pos_emb_raw, self.pos_row_norm, self.sigma)
            head_w = _pos_softplus(self.lm_head_raw, self.head_scale, self.sigma)
            l_scale = 0.1 + F.softplus(self.logit_scale_raw / self.sigma_ls)
            return tok_w, pos_w, head_w, l_scale
        return self.tok_emb.weight, self.pos_emb.weight, self.lm_head.weight, self.logit_scale

    def forward(
        self,
        input_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_trace: bool = False,
    ) -> Dict[str, object]:
        bsz, seq_len = input_ids.shape
        tok_w, pos_w, head_w, l_scale = self.effective_io()
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = F.embedding(input_ids, tok_w) + F.embedding(pos, pos_w)

        traces: List[Dict[str, torch.Tensor]] = []
        homeo_sum = x.new_zeros(())
        for blk in self.blocks:
            tr = blk(x, valid_mask=valid_mask)
            x = tr["x_out"]
            homeo_sum = homeo_sum + tr["homeo_loss"]
            if return_trace:
                traces.append(tr)

        logits = l_scale * F.linear(self.final_norm(x), head_w)
        out: Dict[str, object] = {
            "logits": logits,
            "last_hidden": x,
            "homeo_loss": homeo_sum / max(1, len(self.blocks)),
        }
        if return_trace:
            out["traces"] = traces
        return out

    @torch.no_grad()
    def enforce_constraints(self) -> None:
        if self.variant in ("A_raw", "C_raw"):
            self.tok_emb.weight.data.clamp_(min=0.0)
            self.pos_emb.weight.data.clamp_(min=0.0)
            self.lm_head.weight.data.clamp_(min=0.0)
            self.logit_scale.data.clamp_(min=0.1)
        self.final_norm.enforce_constraints()
        for blk in self.blocks:
            blk.enforce_constraints()

    def iter_effective_constrained_tensors(self) -> List[Tuple[str, torch.Tensor]]:
        tok_w, pos_w, head_w, l_scale = self.effective_io()
        items: List[Tuple[str, torch.Tensor]] = [
            ("tok_emb", tok_w),
            ("pos_emb", pos_w),
            ("lm_head", head_w),
            ("logit_scale", l_scale),
            ("final_norm", self.final_norm.effective_weight()),
        ]
        for i, blk in enumerate(self.blocks, 1):
            a_s, m_s = blk.effective_scales()
            items.append((f"L{i}.norm1", blk.norm1.effective_weight()))
            items.append((f"L{i}.norm2", blk.norm2.effective_weight()))
            items.append((f"L{i}.attn_scale", a_s))
            items.append((f"L{i}.mlp_scale", m_s))
            for k, v in blk.attn.effective_weights().items():
                items.append((f"L{i}.attn.{k}", v))
            for k, v in blk.mlp.effective_weights(blk.norm2.effective_weight()).items():
                if k not in ("rho", "max_pre"):
                    items.append((f"L{i}.mlp.{k}", v))
        return items


def describe_constraints(cfg: TinyConfig) -> Dict[str, object]:
    if cfg.variant == "signed":
        return {
            "family": "signed_control",
            "weights_nonneg": False,
            "activations_nonneg": False,
            "cp_factorized": False,
            "stabilization": "none",
            "optimizer": "AdamW(weight_decay=0.01)",
            "mlp_form": "ReLU(u @ W_up^T + b) @ W_down^T",
            "attn_form": "standard Q/K/V/O causal softmax",
        }
    if cfg.variant == "A_raw":
        return {
            "family": "A_nonneg_weights_thresholds",
            "weights_nonneg": True,
            "activations_nonneg": True,
            "cp_factorized": False,
            "stabilization": "none (legacy PGD clamp >= 0, free tau >= 0, AdamW wd=0.01)",
            "optimizer": "AdamW(weight_decay=0.01) + post-step PGD clamp",
            "mlp_form": "ReLU(u @ W_up^T - tau) @ W_down^T with W_up, W_down, tau >= 0",
            "attn_form": "nonnegative Q/K/V/O >= 0 causal softmax",
        }
    if cfg.variant == "A_stab":
        return {
            "family": "A_nonneg_weights_thresholds",
            "weights_nonneg": True,
            "activations_nonneg": True,
            "cp_factorized": False,
            "stabilization": (
                "ONS-Convex: Jacobian-matched softplus positive reparam (wd=0), unit-RMS positive RMSNorm & "
                "embeddings, Positive Convex-RMS Residual (1-g)*rms_unit(x) + g*rms_unit(sublayer), "
                "row-L2-normalized Q/K/V/O + positive attn temp kappa_h, scale-coupled cosine threshold "
                f"tau_j = rho_j * sqrt(d) * ||w_j * gamma||_2 (rho in [{cfg.rho_min}, {cfg.rho_max}]), "
                f"homeostatic anti-silence margin (coef={cfg.homeo_coef})"
            ),
            "optimizer": "Adam(weight_decay=0.0) on unconstrained smooth logits",
            "mlp_form": "ReLU(u @ W_up^T - tau) @ W_down^T with W_up, W_down, tau > 0",
            "attn_form": "row-L2-normalized nonnegative Q/K/V/O > 0 + positive kappa_h",
        }
    if cfg.variant == "B_div":
        return {
            "family": "B_nonneg_group_divisive_competition",
            "weights_nonneg": True,
            "activations_nonneg": True,
            "cp_factorized": False,
            "div_group_size": cfg.div_group_size,
            "stabilization": (
                "ONS-Convex backbone (softplus positive reparam wd=0, unit-RMS positive RMSNorm & embeddings, "
                "Positive Convex-RMS Residual, row-L2-normalized Q/K/V/O + positive attn temp kappa_h) + "
                f"nonnegative group divisive competition (g={cfg.div_group_size}, p={cfg.div_power}, zero subtractions/thresholds)"
            ),
            "optimizer": "Adam(weight_decay=0.0) on unconstrained smooth logits",
            "mlp_form": (
                f"h_{{k,m}} = z_{{k,m}} * z_{{k,m}}^{cfg.div_power} / (sigma_k + sum_j z_{{k,j}}^{cfg.div_power}), "
                "out = h @ W_down^T (W_up, W_down, sigma > 0)"
            ),
            "attn_form": "row-L2-normalized nonnegative Q/K/V/O > 0 + positive kappa_h",
        }
    if cfg.variant == "C_raw":
        return {
            "family": "C_nonneg_cp_factors",
            "weights_nonneg": True,
            "activations_nonneg": True,
            "cp_factorized": True,
            "stabilization": "none (legacy PGD clamp >= 0, free tau >= 0, AdamW wd=0.01)",
            "optimizer": "AdamW(weight_decay=0.01) + post-step PGD clamp",
            "mlp_form": "ReLU(u @ B - tau) @ B^T with B, tau >= 0 (active Jacobian B_S B_S^T in CP_d)",
            "attn_form": "CP QK kernel B_qk B_qk^T and CP VO operator B_vo B_vo^T (B_qk, B_vo >= 0)",
        }
    if cfg.variant == "C_stab":
        return {
            "family": "C_nonneg_cp_factors",
            "weights_nonneg": True,
            "activations_nonneg": True,
            "cp_factorized": True,
            "stabilization": (
                "ONS-Convex-CP: Jacobian-matched softplus positive reparam (wd=0), unit-RMS positive RMSNorm & "
                "embeddings, Positive Convex-RMS Residual, col-L2-normalized B_qk + positive attn temp kappa_h, "
                "Frobenius-preserved B_vo, col-norm-stabilized B_mlp + scale-coupled cosine threshold "
                f"tau_j = rho_j * sqrt(d) * ||B_:,j * gamma||_2 (rho in [{cfg.rho_min}, {cfg.rho_max}]), "
                f"homeostatic anti-silence margin (coef={cfg.homeo_coef})"
            ),
            "optimizer": "Adam(weight_decay=0.0) on unconstrained smooth logits",
            "mlp_form": "ReLU(u @ B - tau) @ B^T with B, tau > 0 (active Jacobian B_S B_S^T in CP_d)",
            "attn_form": "CP QK kernel kappa_h * B_qk B_qk^T and CP VO operator B_vo B_vo^T (B_qk, B_vo, kappa > 0)",
        }
    raise ValueError(cfg.variant)


# ---------------------------------------------------------------------------
# Data Loading & Integrity Audit (Stage 1 ONLY, zero test access)
# ---------------------------------------------------------------------------

def load_stage1_slices(
    train_steps: int = 200,
    batch_size: int = 32,
    context: int = 128,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor, List[str]]], Dict[str, object]]:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for fname in ("train_1.bin", "train_1.jsonl", "val_1.bin", "val_1.jsonl"):
        actual = _sha256(DATA / fname)
        expected = manifest["sha256"][fname]
        assert actual == expected, f"SHA-256 mismatch for {fname}: {actual} != {expected}"

    def _inspect_slice(split: str, max_batches: Optional[int]) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor, List[str]]], Dict[str, object], set, set]:
        base = DATA / f"{split}_1"
        ids_mm = np.memmap(base.with_suffix(".bin"), mode="r", dtype="<u2")
        # Also cross-check bit-for-bit against curriculum.loader.batches!
        loader_iter = batches(1, split, batch_size=batch_size, context=context, data=DATA)

        out_batches: List[Tuple[torch.Tensor, torch.Tensor, List[str]]] = []
        cur_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        cur_modes: List[str] = []
        offset = 0
        examples = 0
        qa_examples = 0
        lm_examples = 0
        split_qa = 0
        split_lm = 0
        sup_tokens = 0
        max_len = 0
        rec_ids = set()
        rec_texts = set()

        with base.with_suffix(".jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                end = offset + r["tokens"]
                win_list = list(windows(ids_mm[offset:end], r["mode"], context))
                if r["mode"] == "qa":
                    qa_examples += 1
                    if len(win_list) != 1:
                        split_qa += 1
                else:
                    lm_examples += 1
                    if len(win_list) != 1:
                        split_lm += 1
                examples += 1
                rec_ids.add(r["id"])
                rec_texts.add(r["text"])
                offset = end

                for pair in win_list:
                    cur_pairs.append(pair)
                    cur_modes.append(r["mode"])
                    if len(cur_pairs) == batch_size:
                        lx, ly = next(loader_iter)
                        # Verify identical alignment with curriculum.loader.batches
                        size = (len(cur_pairs), max(len(a) for a, _ in cur_pairs))
                        xs = np.full(size, PAD, dtype=np.int64)
                        ys = np.full(size, IGNORE, dtype=np.int64)
                        for idx, (ax, ay) in enumerate(cur_pairs):
                            xs[idx, : len(ax)] = ax
                            ys[idx, : len(ay)] = ay
                        assert np.array_equal(xs, lx) and np.array_equal(ys, ly), "Loader alignment mismatch!"
                        sup_tokens += int((ys != IGNORE).sum())
                        max_len = max(max_len, xs.shape[1])
                        out_batches.append((torch.from_numpy(xs), torch.from_numpy(ys), list(cur_modes)))
                        cur_pairs.clear()
                        cur_modes.clear()
                        if max_batches is not None and len(out_batches) >= max_batches:
                            break
                if max_batches is not None and len(out_batches) >= max_batches:
                    break

        if max_batches is None and cur_pairs:
            lx, ly = next(loader_iter)
            size = (len(cur_pairs), max(len(a) for a, _ in cur_pairs))
            xs = np.full(size, PAD, dtype=np.int64)
            ys = np.full(size, IGNORE, dtype=np.int64)
            for idx, (ax, ay) in enumerate(cur_pairs):
                xs[idx, : len(ax)] = ax
                ys[idx, : len(ay)] = ay
            assert np.array_equal(xs, lx) and np.array_equal(ys, ly), "Final batch loader mismatch!"
            sup_tokens += int((ys != IGNORE).sum())
            max_len = max(max_len, xs.shape[1])
            out_batches.append((torch.from_numpy(xs), torch.from_numpy(ys), list(cur_modes)))

        assert split_qa == 0, f"Split QA questions detected in {split}_1: {split_qa}"
        stats = {
            "batches": len(out_batches),
            "examples": examples,
            "qa_examples": qa_examples,
            "lm_examples": lm_examples,
            "split_qa_examples": split_qa,
            "split_lm_examples": split_lm,
            "supervised_tokens": sup_tokens,
            "max_seq_len_observed": max_len,
        }
        return out_batches, stats, rec_ids, rec_texts

    train_full, train_stats, train_ids, train_texts = _inspect_slice("train", max_batches=train_steps)
    val_full, val_stats, val_ids, val_texts = _inspect_slice("val", max_batches=None)

    id_overlap = len(train_ids & val_ids)
    text_overlap = len(train_texts & val_texts)
    assert id_overlap == 0, f"Train/val ID overlap detected: {id_overlap}"
    assert text_overlap == 0, f"Train/val text overlap detected: {text_overlap}"

    # Compute empirical unigram baseline on val_1 from the exact train_1 slice
    vocab_size = int(manifest["vocabulary"])
    counts = np.ones(vocab_size, dtype=np.float64) * 1e-6  # tiny Laplace smoothing
    for _, y, _ in train_full:
        valid_y = y[y != IGNORE].numpy()
        np.add.at(counts, valid_y, 1.0)
    probs = counts / counts.sum()
    log_probs = np.log(probs)
    unigram_nll_sum = 0.0
    val_tok_check = 0
    for _, y, _ in val_full:
        valid_y = y[y != IGNORE].numpy()
        unigram_nll_sum += float(-log_probs[valid_y].sum())
        val_tok_check += int(valid_y.size)
    assert val_tok_check == val_stats["supervised_tokens"]

    train_batches = [(x, y) for x, y, _ in train_full]
    audit = {
        "stage": 1,
        "vocab_size": vocab_size,
        "context_window": context,
        "batch_size": batch_size,
        "train_slice": train_stats,
        "val_slice": val_stats,
        "train_val_id_overlap": id_overlap,
        "train_val_text_overlap": text_overlap,
        "test_split_accessed": False,
        "reference_val_baselines": {
            "uniform_nll": math.log(vocab_size),
            "uniform_ppl": float(vocab_size),
            "unigram_nll": unigram_nll_sum / val_tok_check,
            "unigram_ppl": math.exp(unigram_nll_sum / val_tok_check),
        },
        "verified_sha256": {
            fname: manifest["sha256"][fname]
            for fname in ("train_1.bin", "train_1.jsonl", "val_1.bin", "val_1.jsonl")
        },
    }
    return train_batches, val_full, audit


# ---------------------------------------------------------------------------
# Comprehensive Evaluation, Sign Checks, Silent Units & Attention Diagnostics
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_model(
    model: TinyConstrainedLM,
    val_batches: List[Tuple[torch.Tensor, torch.Tensor, List[str]]],
    full_diagnostics: bool = True,
) -> Dict[str, object]:
    was_training = model.training
    model.eval()
    cfg = model.cfg
    n_layers = cfg.n_layers

    total_nll = 0.0
    total_toks = 0
    qa_nll = 0.0
    qa_toks = 0
    lm_nll = 0.0
    lm_toks = 0

    fires = torch.zeros(n_layers, cfg.d_ff, dtype=torch.int64)
    attn_upd_sq = torch.zeros(n_layers, dtype=torch.float64)
    attn_in_sq = torch.zeros(n_layers, dtype=torch.float64)
    mlp_upd_sq = torch.zeros(n_layers, dtype=torch.float64)
    mlp_in_sq = torch.zeros(n_layers, dtype=torch.float64)
    blk_upd_sq = torch.zeros(n_layers, dtype=torch.float64)
    blk_in_sq = torch.zeros(n_layers, dtype=torch.float64)

    attn_ent_sum = torch.zeros(n_layers, dtype=torch.float64)
    attn_ent_norm_sum = torch.zeros(n_layers, dtype=torch.float64)
    attn_bos_sum = torch.zeros(n_layers, dtype=torch.float64)
    attn_ent_count = 0

    hoyer_sum = torch.zeros(n_layers, dtype=torch.float64)
    hoyer_count = torch.zeros(n_layers, dtype=torch.int64)
    div_winner_share_sum = torch.zeros(n_layers, dtype=torch.float64)
    div_winner_count = 0

    cos_sum = 0.0
    cos_seqs = 0

    min_res = float("inf")
    neg_res_cnt = 0
    tot_res_cnt = 0
    min_mlp = float("inf")
    neg_mlp_cnt = 0
    tot_mlp_cnt = 0
    min_attn_out = float("inf")
    neg_attn_cnt = 0
    tot_attn_cnt = 0
    all_acts_finite = True
    all_logits_finite = True

    active_mlp_cols = [torch.zeros(cfg.d_ff, dtype=torch.bool) for _ in range(n_layers)]

    for x, y, modes in val_batches:
        valid = y != IGNORE  # (B, T)
        out = model(x, valid_mask=valid, return_trace=full_diagnostics)
        logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
        if not torch.isfinite(logits).all().item():
            all_logits_finite = False

        # Token-weighted NLL (overall + QA vs LM breakdown)
        per_tok_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            ignore_index=IGNORE,
            reduction="none",
        ).view_as(y)
        valid_f = valid.to(per_tok_loss.dtype)
        total_nll += float((per_tok_loss * valid_f).sum().item())
        total_toks += int(valid.sum().item())

        qa_rows = torch.tensor([m == "qa" for m in modes], dtype=torch.bool)
        if qa_rows.any():
            m_qa = valid[qa_rows]
            qa_nll += float((per_tok_loss[qa_rows] * m_qa.to(per_tok_loss.dtype)).sum().item())
            qa_toks += int(m_qa.sum().item())
        if (~qa_rows).any():
            m_lm = valid[~qa_rows]
            lm_nll += float((per_tok_loss[~qa_rows] * m_lm.to(per_tok_loss.dtype)).sum().item())
            lm_toks += int(m_lm.sum().item())

        if not full_diagnostics:
            continue

        traces: List[Dict[str, torch.Tensor]] = out["traces"]  # type: ignore[assignment]
        for l_idx, tr in enumerate(traces):
            x_in_ref = tr["x_in_ref"][valid]
            x_mid_ref = tr["x_mid_ref"][valid]
            x_out = tr["x_out"][valid]
            a_out = tr["attn_out"][valid]
            a_delta = tr["attn_delta"][valid]
            m_delta = tr["mlp_delta"][valid]
            h = tr["mlp_act"][valid]

            if not (torch.isfinite(x_out).all().item() and torch.isfinite(h).all().item() and torch.isfinite(a_out).all().item()):
                all_acts_finite = False

            min_res = min(min_res, float(x_out.min().item()))
            neg_res_cnt += int((x_out < -1e-7).sum().item())
            tot_res_cnt += x_out.numel()

            min_mlp = min(min_mlp, float(h.min().item()))
            neg_mlp_cnt += int((h < -1e-7).sum().item())
            tot_mlp_cnt += h.numel()

            min_attn_out = min(min_attn_out, float(a_out.min().item()))
            neg_attn_cnt += int((a_out < -1e-7).sum().item())
            tot_attn_cnt += a_out.numel()

            fired = h > 1e-6
            fires[l_idx] += fired.sum(dim=0)
            active_mlp_cols[l_idx] |= fired.any(dim=0)

            attn_upd_sq[l_idx] += float(a_delta.double().square().sum().item())
            attn_in_sq[l_idx] += float(x_in_ref.double().square().sum().item())
            mlp_upd_sq[l_idx] += float(m_delta.double().square().sum().item())
            mlp_in_sq[l_idx] += float(x_mid_ref.double().square().sum().item())
            blk_upd_sq[l_idx] += float((x_out - x_in_ref).double().square().sum().item())
            blk_in_sq[l_idx] += float(x_in_ref.double().square().sum().item())

            # Hoyer sparsity of MLP activations per token: (sqrt(n) - L1/L2) / (sqrt(n) - 1)
            n_u = float(h.size(-1))
            l1 = h.abs().sum(dim=-1)
            l2 = h.pow(2).sum(dim=-1).sqrt()
            nz = l2 > 1e-9
            if nz.any():
                hoyer = (math.sqrt(n_u) - (l1[nz] / l2[nz])) / (math.sqrt(n_u) - 1.0)
                hoyer_sum[l_idx] += float(hoyer.double().sum().item())
                hoyer_count[l_idx] += int(nz.sum().item())

            if cfg.variant == "B_div":
                g = cfg.div_group_size
                hg = h.view(-1, cfg.d_ff // g, g)
                share = hg.max(dim=-1).values / hg.sum(dim=-1).clamp(min=1e-9)
                div_winner_share_sum[l_idx] += float(share.double().mean(dim=-1).sum().item())
                if l_idx == 0:
                    div_winner_count += int(hg.size(0))

            # Attention entropy on valid positions with pos >= 1 (so log(pos+1) > 0)
            ap = tr["attn_probs"]  # (B, H, T, T)
            p = ap.double().clamp(min=1e-12)
            ent = -(p * p.log()).sum(dim=-1)  # (B, H, T)
            ent_mean_h = ent.mean(dim=1)  # (B, T)
            seq_len = valid.size(1)
            pos_idx = torch.arange(seq_len, device=valid.device)
            valid_pos = valid & (pos_idx.unsqueeze(0) >= 1)
            if valid_pos.any():
                max_ent = torch.log(pos_idx.double() + 1.0).unsqueeze(0).expand_as(ent_mean_h)
                attn_ent_sum[l_idx] += float(ent_mean_h[valid_pos].sum().item())
                attn_ent_norm_sum[l_idx] += float((ent_mean_h[valid_pos] / max_ent[valid_pos]).sum().item())
                bos_prob = ap[:, :, :, 0].double().mean(dim=1)  # (B, T) mean attn mass on pos 0 (BOS)
                attn_bos_sum[l_idx] += float(bos_prob[valid_pos].sum().item())
                if l_idx == 0:
                    attn_ent_count += int(valid_pos.sum().item())

        # Pairwise off-diagonal token cosine similarity in final residual stream (valid tokens per seq)
        final_h = traces[-1]["x_out"].float()  # (B, T, d)
        hn = F.normalize(final_h, dim=-1)
        cm = torch.bmm(hn, hn.transpose(1, 2))
        eye = torch.eye(cm.size(1), device=cm.device, dtype=torch.bool).unsqueeze(0)
        pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1) & (~eye)
        pair_counts = pair_mask.sum(dim=(1, 2))
        has_pairs = pair_counts > 0
        if has_pairs.any():
            seq_means = (cm * pair_mask.float()).sum(dim=(1, 2))[has_pairs] / pair_counts[has_pairs].float()
            cos_sum += float(seq_means.sum().item())
            cos_seqs += int(has_pairs.sum().item())

    val_nll = total_nll / max(1, total_toks)
    result: Dict[str, object] = {
        "val_loss": val_nll,
        "val_ppl": math.exp(min(20.0, val_nll)),
        "val_qa_loss": qa_nll / max(1, qa_toks),
        "val_qa_ppl": math.exp(min(20.0, qa_nll / max(1, qa_toks))),
        "val_lm_loss": lm_nll / max(1, lm_toks),
        "val_lm_ppl": math.exp(min(20.0, lm_nll / max(1, lm_toks))),
        "val_tokens": total_toks,
        "val_qa_tokens": qa_toks,
        "val_lm_tokens": lm_toks,
    }

    if not full_diagnostics:
        if was_training:
            model.train()
        return result

    # Weight & parameter sign checks + unreachable bound (exact match to checkpoint_audit.py)
    eff_items = model.iter_effective_constrained_tensors()
    all_raw_params = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    all_eff_w = torch.cat([t.detach().reshape(-1) for _, t in eff_items])
    weights_finite = bool(torch.isfinite(all_raw_params).all().item() and torch.isfinite(all_eff_w).all().item())

    unreachable_by_layer: Optional[List[int]] = None
    smallest_pos_gap: Optional[float] = None
    taus_min: Optional[float] = None
    rho_summary: Optional[List[Dict[str, float]]] = None

    if cfg.variant in ("A_raw", "A_stab", "C_raw", "C_stab"):
        unreachable_by_layer = []
        pos_gaps: List[float] = []
        tau_mins: List[float] = []
        rho_summary = []
        for blk in model.blocks:
            gamma = blk.norm2.effective_weight().double()
            mw = blk.mlp.effective_weights(blk.norm2.effective_weight())
            tau = mw["tau"].double()
            tau_mins.append(float(tau.min().item()))
            if cfg.variant in ("A_raw", "A_stab"):
                w_col = mw["up"].double().transpose(0, 1)  # (d, d_ff)
            else:
                w_col = mw["B"].double()  # (d, d_ff)
            # Exact Cauchy-Schwarz reachable upper bound from curriculum/checkpoint_audit.py
            col_norm = (w_col * gamma[:, None]).norm(dim=0)
            gap = tau - math.sqrt(cfg.d_model) * col_norm
            unreachable_by_layer.append(int((gap > 0).sum().item()))
            pos_gaps.extend(gap[gap > 0].tolist())
            if "rho" in mw:
                r = mw["rho"].detach().float()
                rho_summary.append({
                    "min": float(r.min().item()),
                    "mean": float(r.mean().item()),
                    "max": float(r.max().item()),
                })
        smallest_pos_gap = min(pos_gaps) if pos_gaps else None
        taus_min = min(tau_mins)

    # Attention matrix / CP factor norms & invariants
    zero_v_layers: List[int] = []
    v_fro_norms: List[float] = []
    o_fro_norms: List[float] = []
    cp_vo_norms: List[float] = []
    attn_scales: List[float] = []
    mlp_scales: List[float] = []
    kappa_by_layer: List[List[float]] = []

    cp_checks: Dict[str, object] = {}
    if cfg.variant in ("C_raw", "C_stab"):
        min_qk, min_vo, min_b = float("inf"), float("inf"), float("inf")
        worst_vo_sym, worst_vo_eig = 0.0, float("inf")
        worst_mlp_sym, worst_mlp_eig = 0.0, float("inf")
        worst_qk_sym, worst_qk_eig = 0.0, float("inf")

    for l_idx, blk in enumerate(model.blocks, 1):
        a_s, m_s = blk.effective_scales()
        attn_scales.append(float(a_s.item()))
        mlp_scales.append(float(m_s.item()))
        aw = blk.attn.effective_weights()
        if "kappa" in aw:
            kappa_by_layer.append([float(v) for v in aw["kappa"].detach().tolist()])

        if cfg.variant in ("C_raw", "C_stab"):
            b_qk = aw["qk"].detach().double()
            b_vo = aw["vo"].detach().double()
            b_mlp = blk.mlp.effective_weights(blk.norm2.effective_weight())["B"].detach().double()
            cp_vo_norms.append(float(b_vo.norm().item()))
            min_qk = min(min_qk, float(b_qk.min().item()))
            min_vo = min(min_vo, float(b_vo.min().item()))
            min_b = min(min_b, float(b_mlp.min().item()))

            m_vo = b_vo @ b_vo.T
            worst_vo_sym = max(worst_vo_sym, float((m_vo - m_vo.T).abs().max().item()))
            worst_vo_eig = min(worst_vo_eig, float(torch.linalg.eigvalsh(m_vo).min().item()))

            cols = active_mlp_cols[l_idx - 1]
            b_act = b_mlp[:, cols] if cols.any() else b_mlp[:, :1]
            m_act = b_act @ b_act.T
            worst_mlp_sym = max(worst_mlp_sym, float((m_act - m_act.T).abs().max().item()))
            worst_mlp_eig = min(worst_mlp_eig, float(torch.linalg.eigvalsh(m_act).min().item()))

            hd = cfg.d_model // cfg.n_heads
            for h_i in range(cfg.n_heads):
                bh = b_qk[:, h_i * hd : (h_i + 1) * hd]
                mh = bh @ bh.T
                worst_qk_sym = max(worst_qk_sym, float((mh - mh.T).abs().max().item()))
                worst_qk_eig = min(worst_qk_eig, float(torch.linalg.eigvalsh(mh).min().item()))
        else:
            v_w = aw["v"].detach().double()
            o_w = aw["o"].detach().double()
            v_fro_norms.append(float(v_w.norm().item()))
            o_fro_norms.append(float(o_w.norm().item()))
            if int(v_w.count_nonzero().item()) == 0 or float(v_w.norm().item()) < 1e-12:
                zero_v_layers.append(l_idx)

    if cfg.variant in ("C_raw", "C_stab"):
        cp_checks = {
            "cp_all_factors_nonneg": bool(min_qk >= -1e-7 and min_vo >= -1e-7 and min_b >= -1e-7),
            "cp_min_qk_factor": min_qk,
            "cp_min_vo_factor": min_vo,
            "cp_min_mlp_factor": min_b,
            "cp_qk_worst_sym_err": worst_qk_sym,
            "cp_qk_worst_min_eig": worst_qk_eig,
            "cp_vo_worst_sym_err": worst_vo_sym,
            "cp_vo_worst_min_eig": worst_vo_eig,
            "cp_active_mlp_worst_sym_err": worst_mlp_sym,
            "cp_active_mlp_worst_min_eig": worst_mlp_eig,
        }

    # Silent unit stats
    never_fired = (fires == 0).sum(dim=1).tolist()
    rarely_fired = (fires.double() / max(1, total_toks) < 0.01).sum(dim=1).tolist()
    always_fired = (fires.double() / max(1, total_toks) > 0.95).sum(dim=1).tolist()
    firing_rates = (fires.double().mean(dim=1) / max(1, total_toks)).tolist()
    total_units = n_layers * cfg.d_ff

    sign_checks = {
        "all_weights_finite": weights_finite,
        "all_acts_finite": all_acts_finite,
        "all_logits_finite": all_logits_finite,
        "min_effective_weight": float(all_eff_w.min().item()),
        "frac_negative_effective_weights": float((all_eff_w < -1e-7).float().mean().item()),
        "weight_near_zero_frac": float((all_eff_w.abs() < 1e-6).float().mean().item()),
        "min_tau": taus_min,
        "min_residual_act": min_res,
        "frac_negative_residual_acts": neg_res_cnt / max(1, tot_res_cnt),
        "min_mlp_act": min_mlp,
        "frac_negative_mlp_acts": neg_mlp_cnt / max(1, tot_mlp_cnt),
        "min_attn_out": min_attn_out,
        "frac_negative_attn_out": neg_attn_cnt / max(1, tot_attn_cnt),
    }
    if cp_checks:
        sign_checks["cp_invariants"] = cp_checks

    # Hard assert non-negativity invariants for all nonnegative variants!
    if model.is_nonneg:
        assert sign_checks["all_weights_finite"] and sign_checks["all_acts_finite"] and sign_checks["all_logits_finite"]
        assert sign_checks["frac_negative_effective_weights"] == 0.0, f"[{cfg.variant}] Negative weight detected!"
        assert sign_checks["frac_negative_residual_acts"] == 0.0, f"[{cfg.variant}] Negative residual act!"
        assert sign_checks["frac_negative_mlp_acts"] == 0.0, f"[{cfg.variant}] Negative MLP act!"
        assert sign_checks["frac_negative_attn_out"] == 0.0, f"[{cfg.variant}] Negative attn out!"
        if cp_checks:
            assert cp_checks["cp_all_factors_nonneg"], f"[{cfg.variant}] CP factor negative!"
        if model.is_stabilized:
            assert all(0.0 < s < 1.0 for s in attn_scales), f"[{cfg.variant}] Convex attn gate out of (0,1): {attn_scales}"
            assert all(0.0 < s < 1.0 for s in mlp_scales), f"[{cfg.variant}] Convex mlp gate out of (0,1): {mlp_scales}"

    mlp_health: Dict[str, object] = {
        "units_per_layer": cfg.d_ff,
        "total_units": total_units,
        "unreachable_by_bound": unreachable_by_layer,
        "unreachable_total": sum(unreachable_by_layer) if unreachable_by_layer is not None else None,
        "unreachable_frac": (sum(unreachable_by_layer) / total_units) if unreachable_by_layer is not None else None,
        "smallest_positive_gap": smallest_pos_gap,
        "never_fired_on_val": never_fired,
        "never_fired_total": int(sum(never_fired)),
        "never_fired_frac": float(sum(never_fired) / total_units),
        "rarely_fired_lt_1pct": rarely_fired,
        "always_fired_gt_95pct": always_fired,
        "firing_rate_by_layer": firing_rates,
        "mean_firing_rate": float(np.mean(firing_rates)),
        "hoyer_sparsity_by_layer": (hoyer_sum / hoyer_count.double().clamp(min=1.0)).tolist(),
        "mlp_all_zero_token_frac_by_layer": (1.0 - hoyer_count.double() / max(1, total_toks)).tolist(),
        "relative_mlp_update": (mlp_upd_sq / mlp_in_sq.clamp(min=1e-12)).sqrt().tolist(),
        "mlp_scale_by_layer": mlp_scales,
    }
    if rho_summary:
        mlp_health["rho_by_layer"] = rho_summary
    if cfg.variant == "B_div":
        mlp_health["div_group_winner_share_by_layer"] = (div_winner_share_sum / max(1, div_winner_count)).tolist()

    attn_health: Dict[str, object] = {
        "relative_attn_update": (attn_upd_sq / attn_in_sq.clamp(min=1e-12)).sqrt().tolist(),
        "relative_block_update": (blk_upd_sq / blk_in_sq.clamp(min=1e-12)).sqrt().tolist(),
        "attn_scale_by_layer": attn_scales,
        "zero_v_layers": zero_v_layers,
        "v_proj_fro_norm": v_fro_norms,
        "o_proj_fro_norm": o_fro_norms,
        "cp_vo_factor_norm": cp_vo_norms,
        "mean_attn_entropy_nats": (attn_ent_sum / max(1, attn_ent_count)).tolist(),
        "mean_attn_entropy_normalized": (attn_ent_norm_sum / max(1, attn_ent_count)).tolist(),
        "mean_attn_on_pos0_bos": (attn_bos_sum / max(1, attn_ent_count)).tolist(),
        "final_token_cosine_sim": cos_sum / max(1, cos_seqs),
    }
    if kappa_by_layer:
        attn_health["kappa_by_layer"] = kappa_by_layer

    result["sign_checks"] = sign_checks
    result["mlp_health"] = mlp_health
    result["attn_health"] = attn_health

    if was_training:
        model.train()
    return result


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_and_eval_variant(
    variant: str,
    train_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    val_batches: List[Tuple[torch.Tensor, torch.Tensor, List[str]]],
    *,
    seed: int = 42,
    lr: float = 4e-3,
    d_model: int = 48,
    n_layers: int = 2,
    n_heads: int = 4,
    d_ff: int = 96,
    homeo_coef: float = 0.50,
    eval_every: int = 50,
) -> Dict[str, object]:
    set_seed(seed)
    cfg = make_variant_config(variant, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, homeo_coef=homeo_coef)
    model = TinyConstrainedLM(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    block_params = sum(p.numel() for p in model.blocks.parameters())

    steps = len(train_batches)
    if model.is_stabilized:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    warmup = max(10, steps // 10)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Step 0 full audit
    init_eval = evaluate_model(model, val_batches, full_diagnostics=True)
    trajectory: List[Dict[str, object]] = [{
        "step": 0,
        "train_loss": None,
        "val_loss": init_eval["val_loss"],
        "val_ppl": init_eval["val_ppl"],
        "val_qa_loss": init_eval["val_qa_loss"],
        "val_lm_loss": init_eval["val_lm_loss"],
        "never_fired_total": init_eval["mlp_health"]["never_fired_total"],
        "unreachable_total": init_eval["mlp_health"]["unreachable_total"],
        "relative_attn_update": init_eval["attn_health"]["relative_attn_update"],
        "mean_attn_on_pos0_bos": init_eval["attn_health"]["mean_attn_on_pos0_bos"],
        "final_token_cosine_sim": init_eval["attn_health"]["final_token_cosine_sim"],
    }]

    t0 = time.perf_counter()
    train_losses: List[float] = []
    homeo_losses: List[float] = []
    trained_tokens = 0
    model.train()

    for step, (x, y) in enumerate(train_batches, 1):
        valid = y != IGNORE
        trained_tokens += int(valid.sum().item())

        optimizer.zero_grad(set_to_none=True)
        out = model(x, valid_mask=valid, return_trace=False)
        logits: torch.Tensor = out["logits"]  # type: ignore[assignment]
        ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE)
        h_loss: torch.Tensor = out["homeo_loss"]  # type: ignore[assignment]
        loss = ce_loss + cfg.homeo_coef * h_loss

        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"[{variant}] Non-finite loss at step {step}: ce={ce_loss.item()}, homeo={h_loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        model.enforce_constraints()
        scheduler.step()

        train_losses.append(float(ce_loss.item()))
        homeo_losses.append(float(h_loss.item()))

        if step % eval_every == 0 and step < steps:
            mid = evaluate_model(model, val_batches, full_diagnostics=True)
            trajectory.append({
                "step": step,
                "train_loss": float(np.mean(train_losses[-eval_every:])),
                "val_loss": mid["val_loss"],
                "val_ppl": mid["val_ppl"],
                "val_qa_loss": mid["val_qa_loss"],
                "val_lm_loss": mid["val_lm_loss"],
                "never_fired_total": mid["mlp_health"]["never_fired_total"],
                "unreachable_total": mid["mlp_health"]["unreachable_total"],
                "relative_attn_update": mid["attn_health"]["relative_attn_update"],
                "mean_attn_on_pos0_bos": mid["attn_health"]["mean_attn_on_pos0_bos"],
                "final_token_cosine_sim": mid["attn_health"]["final_token_cosine_sim"],
            })
            model.train()

    elapsed_sec = time.perf_counter() - t0
    final_eval = evaluate_model(model, val_batches, full_diagnostics=True)
    trajectory.append({
        "step": steps,
        "train_loss": float(np.mean(train_losses[-min(20, len(train_losses)):])),
        "val_loss": final_eval["val_loss"],
        "val_ppl": final_eval["val_ppl"],
        "val_qa_loss": final_eval["val_qa_loss"],
        "val_lm_loss": final_eval["val_lm_loss"],
        "never_fired_total": final_eval["mlp_health"]["never_fired_total"],
        "unreachable_total": final_eval["mlp_health"]["unreachable_total"],
        "relative_attn_update": final_eval["attn_health"]["relative_attn_update"],
        "mean_attn_on_pos0_bos": final_eval["attn_health"]["mean_attn_on_pos0_bos"],
        "final_token_cosine_sim": final_eval["attn_health"]["final_token_cosine_sim"],
    })

    print(
        f"[{variant:7s} | seed={seed}] "
        f"val_loss={final_eval['val_loss']:.4f} (ppl={final_eval['val_ppl']:.2f}, "
        f"qa={final_eval['val_qa_loss']:.4f}, lm={final_eval['val_lm_loss']:.4f}) | "
        f"silent={final_eval['mlp_health']['never_fired_total']}/{final_eval['mlp_health']['total_units']} "
        f"(unreach={final_eval['mlp_health']['unreachable_total']}) | "
        f"attn_upd={[round(v, 4) for v in final_eval['attn_health']['relative_attn_update']]} | "
        f"cos={final_eval['attn_health']['final_token_cosine_sim']:.3f} | "
        f"{elapsed_sec:.1f}s",
        flush=True,
    )

    return {
        "variant": variant,
        "seed": seed,
        "config": cfg.to_dict(),
        "constraints": describe_constraints(cfg),
        "param_count": int(total_params),
        "block_param_count": int(block_params),
        "train_steps": steps,
        "trained_tokens": trained_tokens,
        "train_time_sec": elapsed_sec,
        "tokens_per_sec": trained_tokens / max(1e-6, elapsed_sec),
        "train_loss_first": train_losses[0],
        "train_loss_last20_mean": float(np.mean(train_losses[-min(20, len(train_losses)):])),
        "homeo_loss_last20_mean": float(np.mean(homeo_losses[-min(20, len(homeo_losses)):])),
        "init_eval": init_eval,
        "final_eval": final_eval,
        "trajectory": trajectory,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny matched CPU stability comparison on stage 1 curriculum.")
    parser.add_argument("--steps", type=int, default=200, help="Number of stage-1 train batches (updates).")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--context", type=int, default=128, help="Context window length.")
    parser.add_argument("--d-model", type=int, default=48, help="Model width (32 or 48).")
    parser.add_argument("--n-layers", type=int, default=2, help="Number of layers.")
    parser.add_argument("--n-heads", type=int, default=4, help="Number of attention heads.")
    parser.add_argument("--d-ff", type=int, default=96, help="MLP hidden width for signed/A/B.")
    parser.add_argument("--lr", type=float, default=4e-3, help="Peak learning rate.")
    parser.add_argument("--homeo-coef", type=float, default=0.50, help="Anti-silence margin coef for A_stab/C_stab.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137], help="Random seeds.")
    parser.add_argument("--variants", type=str, nargs="+", default=list(ALL_VARIANTS), help="Variants to run.")
    parser.add_argument("--out", type=str, default=str(OUT_DIR / "results.json"), help="Output JSON path.")
    args = parser.parse_args()

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print(
        f"CPU threads: intra={torch.get_num_threads()}, interop={torch.get_num_interop_threads()} | "
        f"torch={torch.__version__}, numpy={np.__version__}",
        flush=True,
    )

    train_batches, val_batches, data_audit = load_stage1_slices(
        train_steps=args.steps,
        batch_size=args.batch_size,
        context=args.context,
    )
    print(
        f"Loaded stage 1: train={data_audit['train_slice']['batches']} batches "
        f"({data_audit['train_slice']['examples']} ex, {data_audit['train_slice']['supervised_tokens']} tok), "
        f"val={data_audit['val_slice']['batches']} batches "
        f"({data_audit['val_slice']['examples']} ex, {data_audit['val_slice']['supervised_tokens']} tok) | "
        f"unigram val_loss={data_audit['reference_val_baselines']['unigram_nll']:.4f} "
        f"(ppl={data_audit['reference_val_baselines']['unigram_ppl']:.2f})",
        flush=True,
    )

    t_all = time.perf_counter()
    runs: List[Dict[str, object]] = []
    for seed in args.seeds:
        print(f"\n--- Seed {seed} ---", flush=True)
        for variant in args.variants:
            res = train_and_eval_variant(
                variant,
                train_batches,
                val_batches,
                seed=seed,
                lr=args.lr,
                d_model=args.d_model,
                n_layers=args.n_layers,
                n_heads=args.n_heads,
                d_ff=args.d_ff,
                homeo_coef=args.homeo_coef,
                eval_every=max(1, args.steps // 4),
            )
            runs.append(res)

    # Aggregate summary by variant across seeds
    summary_by_variant: Dict[str, Dict[str, object]] = {}
    for variant in args.variants:
        v_runs = [r for r in runs if r["variant"] == variant]
        val_losses = [r["final_eval"]["val_loss"] for r in v_runs]
        val_ppls = [r["final_eval"]["val_ppl"] for r in v_runs]
        val_qa = [r["final_eval"]["val_qa_loss"] for r in v_runs]
        val_lm = [r["final_eval"]["val_lm_loss"] for r in v_runs]
        silent_fracs = [r["final_eval"]["mlp_health"]["never_fired_frac"] for r in v_runs]
        unreach_fracs = [
            r["final_eval"]["mlp_health"]["unreachable_frac"]
            for r in v_runs
            if r["final_eval"]["mlp_health"]["unreachable_frac"] is not None
        ]
        attn_l1 = [r["final_eval"]["attn_health"]["relative_attn_update"][0] for r in v_runs]
        attn_l2 = [r["final_eval"]["attn_health"]["relative_attn_update"][1] for r in v_runs]
        cos_vals = [r["final_eval"]["attn_health"]["final_token_cosine_sim"] for r in v_runs]
        summary_by_variant[variant] = {
            "seeds": [r["seed"] for r in v_runs],
            "param_count": v_runs[0]["param_count"],
            "block_param_count": v_runs[0]["block_param_count"],
            "val_loss_mean": float(np.mean(val_losses)),
            "val_loss_std": float(np.std(val_losses)),
            "val_ppl_mean": float(np.mean(val_ppls)),
            "val_qa_loss_mean": float(np.mean(val_qa)),
            "val_lm_loss_mean": float(np.mean(val_lm)),
            "never_fired_frac_mean": float(np.mean(silent_fracs)),
            "unreachable_frac_mean": float(np.mean(unreach_fracs)) if unreach_fracs else None,
            "relative_attn_update_mean": [float(np.mean(attn_l1)), float(np.mean(attn_l2))],
            "final_token_cosine_sim_mean": float(np.mean(cos_vals)),
            "all_sign_checks_passed": all(
                r["final_eval"]["sign_checks"]["all_weights_finite"]
                and r["final_eval"]["sign_checks"]["all_acts_finite"]
                and (
                    variant == "signed"
                    or (
                        r["final_eval"]["sign_checks"]["frac_negative_effective_weights"] == 0.0
                        and r["final_eval"]["sign_checks"]["frac_negative_residual_acts"] == 0.0
                        and r["final_eval"]["sign_checks"]["frac_negative_mlp_acts"] == 0.0
                        and r["final_eval"]["sign_checks"]["frac_negative_attn_out"] == 0.0
                    )
                )
                for r in v_runs
            ),
        }

    payload = {
        "meta": {
            "torch_version": str(torch.__version__),
            "numpy_version": str(np.__version__),
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "total_wall_sec": time.perf_counter() - t_all,
            "args": vars(args),
        },
        "data_audit": data_audit,
        "summary_by_variant": summary_by_variant,
        "runs": runs,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved raw results to {out_path} ({payload['meta']['total_wall_sec']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
