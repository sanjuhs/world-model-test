"""Track 1A & 1B: 2L-vs-8L signed ablation ladder and Role-Split Induction Attention.

Runs isolated from archived Phase 0 / 0.5 / 1.5 scripts so historical SHA-256
provenance stays untouched. Supports running one arm+seed per process so 4
single-threaded CPU workers can run concurrently.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import phase0_binding as base
from . import phase0_health as health
from .network import Tiny, rms, unit, weight
from .phase0_model import Phase0LM, columns, position_buffers, rotate
from .progression import RUNS, write_json

OUT = RUNS / 'track1' / 'binding'
ALL_HEADS = (0, 1, 2, 3)
ODD_HEADS = (1, 3)
EVEN_HEADS = (0, 2)
DATA_SEED = 101
DATA_HASH = '9214553697fd1abef403ac003cfa07a728515b7307954a28a66c5e72685180d1'
PASS = 1561
STEPS = 2 * PASS
SCALE = 12.0
READ_SCALE = 18.0
GATE_SCENES = 361

ARMS = (
    # Track 1A: 2L vs 8L signed ReLU ablation ladder
    't1a_tiny_2L',
    't1a_p0_2L',
    't1a_p0_8L_base',
    't1a_p0_8L_lr7',
    't1a_p0_8L_init02',
    't1a_p0_8L_scaleinv',
    # Track 1B: Role-Split Induction Attention (CP-match + asymmetric-shift)
    't1b_nonneg_qk_all',
    't1b_nonneg_rolesplit',
    't1b_signed_rolesplit_rms',
    't1b_semi_rolesplit_rms',
    't1b_signed_rolesplit_std',
    't1b_semi_rolesplit_alibi',
)


def alibi_bias(length: int, heads: int, strict_past_heads: tuple[int, ...] = ()) -> torch.Tensor:
    pos = torch.arange(length)
    distance = pos[:, None] - pos[None, :]
    slopes = 2.0 ** (-torch.linspace(1.0, 8.0, heads))
    bias = -slopes[:, None, None] * distance
    bias = bias.masked_fill(distance < 0, float('-inf'))
    for h in strict_past_heads:
        # Strict-past heads cannot attend to self except position 0 fallback.
        bias[h].diagonal().fill_(float('-inf'))
        bias[h, 0, 0] = 0.0
    return bias


def positive_prior(length: int, heads: int, strict_past_heads: tuple[int, ...] = ()) -> torch.Tensor:
    pos = torch.arange(length)
    distance = pos[:, None] - pos[None, :]
    slopes = 2.0 ** (-torch.linspace(1.0, 8.0, heads))
    prior = torch.exp(-slopes[:, None, None] * distance.clamp_min(0))
    mask = (distance >= 0).unsqueeze(0).repeat(heads, 1, 1)
    for h in strict_past_heads:
        mask[h] = distance >= 1
        mask[h, 0, 0] = True
    return prior * mask


class StrictRoleSplitBlock(nn.Module):
    """Strictly nonnegative block with optional Q/K tying and strict-past CP-match heads."""

    def __init__(self, dim: int, heads: int, tied: tuple[int, ...],
                 strict_past: tuple[int, ...], density: float = 0.05):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.tied = tuple(sorted(tied))
        self.strict_past = tuple(sorted(strict_past))
        self.strict = True
        self.q = weight(dim, dim, True, density)
        if len(self.tied) < heads:
            full_k = weight(dim, dim, True, density)
            chunks = full_k.detach().chunk(heads, dim=1)
            free = [c for i, c in enumerate(chunks) if i not in self.tied]
            self.free_k = nn.Parameter(torch.cat(free, dim=1).contiguous())
        self.v = weight(dim, dim, True, density)
        self.w = weight(dim, dim, True, density)
        self.up = weight(dim, dim * 4, True, 0.06)
        self.att_gate = nn.Parameter(torch.full((dim,), 0.1))
        self.mlp_gate = nn.Parameter(torch.full((dim,), 0.1))

    @property
    def k(self) -> torch.Tensor:
        if not self.tied:
            return self.free_k
        if len(self.tied) == self.heads:
            return self.q
        free = iter(self.free_k.chunk(self.heads - len(self.tied), dim=1))
        q_chunks = self.q.chunk(self.heads, dim=1)
        return torch.cat([q_chunks[i] if i in self.tied else next(free)
                          for i in range(self.heads)], dim=1)

    @property
    def o(self) -> torch.Tensor:
        return self.w.T

    @torch.no_grad()
    def constrain(self) -> None:
        for name, p in self.named_parameters():
            if p.ndim == 2:
                columns(p)
        self.att_gate.clamp_(0.0, 1.0)
        self.mlp_gate.clamp_(0.0, 1.0)

    def forward(self, x: torch.Tensor, prior: torch.Tensor):
        n, t, d = x.shape

        def split(y: torch.Tensor) -> torch.Tensor:
            return y.view(n, t, self.heads, d // self.heads).transpose(1, 2)

        def merge(y: torch.Tensor) -> torch.Tensor:
            return y.transpose(1, 2).reshape(n, t, d)

        q = unit(split(x @ self.q))
        k = unit(split(x @ self.k))
        # Cosine scores bounded by 12 so exp stays finite without signed max subtraction.
        a = (SCALE * (q @ k.transpose(-2, -1))).exp() * prior[:, :t, :t]
        a = a / a.sum(-1, keepdim=True)
        values = split(x @ self.v)
        delta = merge(a @ values) @ self.o
        update = self.att_gate * rms(delta)
        u = rms(x + update)
        z = unit(u) @ self.up
        groups = z.reshape(n, t, -1, 8).square().square()
        h = (groups / (0.125 ** 4 + groups.sum(-1, keepdim=True))).reshape_as(z)
        y = u + self.mlp_gate * rms(h @ self.up.T)
        y = rms(y.square() / (0.15 + y))
        return y, (h, a, update, y, u, z)


class SignedRoleSplitBlock(nn.Module):
    """Signed or Semi-Nonnegative ReLU block with Role-Split Induction Attention.

    Supports:
      - attn_mode='rope': standard RoPE on all heads (used by t1a_p0_8L_scaleinv)
      - attn_mode='hybrid_rope_alibi': even/untied heads use RoPE causal; odd/tied heads use unit-cosine ALiBi strict-past
      - attn_mode='all_alibi': all heads use unit-cosine ALiBi; tied heads are strict-past
    """

    def __init__(self, dim: int, heads: int, depth: int, tied: tuple[int, ...] = (),
                 strict_past: tuple[int, ...] = (), attn_mode: str = 'hybrid_rope_alibi',
                 residual_mode: str = 'rms', semi: bool = False, init_std: float | None = None):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.tied = tuple(sorted(tied))
        self.strict_past = tuple(sorted(strict_past))
        self.attn_mode = attn_mode
        self.residual_mode = residual_mode
        self.semi = semi
        self.strict = False

        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        std_in = 0.02
        std_out = (0.02 / math.sqrt(2 * depth)) if init_std is None else init_std

        self.q = nn.Parameter(torch.randn(dim, dim) * std_in)
        full_k = torch.randn(dim, dim) * std_in
        if len(self.tied) < heads:
            chunks = full_k.chunk(heads, dim=1)
            free = [c for i, c in enumerate(chunks) if i not in self.tied]
            self.free_k = nn.Parameter(torch.cat(free, dim=1).contiguous())
        self.v = nn.Parameter(torch.randn(dim, dim) * std_in)
        self.o = nn.Parameter(torch.randn(dim, dim) * std_out)
        self.up = nn.Parameter(torch.randn(dim, 4 * dim) * std_in)
        self.down = nn.Parameter(torch.randn(4 * dim, dim) * std_out)
        self.constrain()

    @property
    def k(self) -> torch.Tensor:
        if not self.tied:
            return self.free_k
        if len(self.tied) == self.heads:
            return self.q
        free = iter(self.free_k.chunk(self.heads - len(self.tied), dim=1))
        q_chunks = self.q.chunk(self.heads, dim=1)
        return torch.cat([q_chunks[i] if i in self.tied else next(free)
                          for i in range(self.heads)], dim=1)

    @torch.no_grad()
    def constrain(self) -> None:
        if self.semi:
            self.down.clamp_(min=0.0)

    def _head_attention(self, x_norm: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                        alibi: torch.Tensor, capture_attn: bool = False):
        n, t, d = x_norm.shape

        def split(y: torch.Tensor) -> torch.Tensor:
            return y.view(n, t, self.heads, self.head_dim).transpose(1, 2)

        q_raw = split(x_norm @ self.q)
        k_raw = split(x_norm @ self.k)
        v_raw = split(x_norm @ self.v)

        if self.attn_mode == 'rope':
            q = rotate(q_raw, cos[:t], sin[:t])
            k = rotate(k_raw, cos[:t], sin[:t])
            if self.residual_mode == 'rms':
                q, k = unit(q), unit(k)
                scores = SCALE * (q @ k.transpose(-2, -1))
            else:
                scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x_norm.device), diagonal=1)
            scores = scores.masked_fill(mask, float('-inf'))
        elif self.attn_mode == 'all_alibi':
            q, k = unit(q_raw), unit(k_raw)
            scores = SCALE * (q @ k.transpose(-2, -1)) + alibi[:, :t, :t]
        elif self.attn_mode == 'hybrid_rope_alibi':
            score_list = []
            causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x_norm.device), diagonal=1)
            for h in range(self.heads):
                qh = q_raw[:, h:h + 1]
                kh = k_raw[:, h:h + 1]
                if h in self.tied:
                    qh, kh = unit(qh), unit(kh)
                    sc = SCALE * (qh @ kh.transpose(-2, -1)) + alibi[h:h + 1, :t, :t]
                else:
                    qh = rotate(qh, cos[:t], sin[:t])
                    kh = rotate(kh, cos[:t], sin[:t])
                    if self.residual_mode == 'rms':
                        qh, kh = unit(qh), unit(kh)
                        sc = SCALE * (qh @ kh.transpose(-2, -1))
                    else:
                        sc = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.head_dim)
                    sc = sc.masked_fill(causal, float('-inf'))
                score_list.append(sc)
            scores = torch.cat(score_list, dim=1)
        else:
            raise ValueError(f'Unknown attn_mode: {self.attn_mode}')

        a = F.softmax(scores, dim=-1)
        mixed = (a @ v_raw).transpose(1, 2).reshape(n, t, d)
        return mixed @ self.o, (a if capture_attn else None)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                alibi: torch.Tensor, capture_attn: bool = False):
        x_norm = self.norm1(x)
        update, attn = self._head_attention(x_norm, cos, sin, alibi, capture_attn=capture_attn)
        if self.residual_mode == 'rms':
            u = rms(x + 0.5 * rms(update))
            z = u @ self.up
            h = F.relu(z)
            out = h @ self.down
            y = rms(u + 0.35 * rms(out))
        else:
            u = x + update
            z = self.norm2(u) @ self.up
            h = F.relu(z)
            y = u + h @ self.down
        return y, (h, attn, update, y, u, z)


class Track1LM(nn.Module):
    """Unified wrapper supporting strict nonnegative, semi-nonnegative, and signed Role-Split LMs."""

    def __init__(self, kind: str, vocab: int, dim: int = 64, layers: int = 8,
                 heads: int = 4, length: int = 128, strict: bool = False,
                 semi: bool = False, tied: tuple[int, ...] = (),
                 strict_past: tuple[int, ...] = (), attn_mode: str = 'hybrid_rope_alibi',
                 residual_mode: str = 'rms', init_std: float | None = None):
        super().__init__()
        self.kind = kind
        self.dim = dim
        self.vocab = vocab
        self.heads = heads
        self.length = length
        self.strict = strict
        self.semi = semi
        self.residual_mode = residual_mode
        self.tied = tuple(sorted(tied))
        self.strict_past = tuple(sorted(strict_past))

        if strict:
            self.embedding = nn.Parameter(weight(dim, vocab, True, 0.1).detach().T.contiguous())
            self.read = weight(dim, vocab, True, 0.1)
            self.temperature = nn.Parameter(torch.ones(()))
            self.bias = nn.Parameter(torch.zeros(vocab))
            self.layers = nn.ModuleList(
                StrictRoleSplitBlock(dim, heads, self.tied, self.strict_past)
                for _ in range(layers)
            )
            self.register_buffer('prior', positive_prior(length, heads, self.strict_past), persistent=False)
        else:
            self.embedding = nn.Parameter(torch.randn(vocab, dim) * 0.02)
            self.read = nn.Parameter(torch.randn(dim, vocab) * 0.02)
            self.norm = nn.RMSNorm(dim, eps=1e-6)
            self.bias = nn.Parameter(torch.zeros(vocab))
            self.layers = nn.ModuleList(
                SignedRoleSplitBlock(
                    dim, heads, layers, tied=self.tied, strict_past=self.strict_past,
                    attn_mode=attn_mode, residual_mode=residual_mode, semi=semi, init_std=init_std,
                )
                for _ in range(layers)
            )
            cos, sin = position_buffers(length, heads, dim // heads, positive=False)
            self.register_buffer('rope_cos', cos, persistent=False)
            self.register_buffer('rope_sin', sin, persistent=False)
            self.register_buffer('alibi', alibi_bias(length, heads, self.strict_past), persistent=False)
        self.constrain()

    @torch.no_grad()
    def constrain(self) -> None:
        if self.strict:
            columns(self.embedding.T)
            columns(self.read)
            self.bias.clamp_(min=0.0)
            self.temperature.clamp_(0.25, 5.0)
        for layer in self.layers:
            layer.constrain()

    def encode(self, ids: torch.Tensor, capture_attn: bool = False):
        t = ids.size(1)
        if t > self.length or t == 0:
            raise ValueError(f'Input length {t} outside [1, {self.length}]')
        x = rms(self.embedding[ids]) if (self.strict or self.residual_mode == 'rms') else self.embedding[ids]
        states, traces = [], []
        for layer in self.layers:
            if self.strict:
                x, trace = layer(x, self.prior)
            else:
                x, trace = layer(x, self.rope_cos, self.rope_sin, self.alibi, capture_attn=capture_attn)
            states.append(x)
            traces.append(trace)
        return states, traces

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        if self.strict:
            return (READ_SCALE * self.temperature * unit(state)) @ self.read + self.bias
        if self.residual_mode == 'rms':
            return READ_SCALE * (unit(state) @ unit(self.read.T).T) + self.bias
        return self.norm(state) @ self.read + self.bias

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode(ids)[0][-1])


def build_arm(arm: str, seed: int) -> tuple[nn.Module, dict]:
    if arm not in ARMS:
        raise ValueError(f'Unknown arm: {arm}')
    vocab = len(base.data.VOCAB)
    torch.manual_seed(seed)
    meta = dict(arm=arm, seed=seed, peak_lr=0.003, strict=False, semi=False,
                tied_heads=[], strict_past_heads=[], attn_mode='rope', residual_mode='std')

    if arm == 't1a_tiny_2L':
        net = Tiny('signed', vocab, length=base.data.MAX_LENGTH, dim=48, layers=2, heads=2)
        net.eval()  # Signed Tiny has no training-time buffers.
        meta.update(peak_lr=0.007, dim=48, layers=2, heads=2, residual_mode='rms_tiny', attn_mode='distance_bias')
    elif arm == 't1a_p0_2L':
        net = Phase0LM('true_transformer', vocab, dim=64, layers=2, heads=4, length=128)
        net.kind = arm
        for layer in net.layers:
            layer.kind = 'relu_signed'
        meta.update(dim=64, layers=2, heads=4)
    elif arm in ('t1a_p0_8L_base', 't1a_p0_8L_lr7', 't1a_p0_8L_init02'):
        net = Phase0LM('true_transformer', vocab, dim=64, layers=8, heads=4, length=128)
        net.kind = arm
        for layer in net.layers:
            layer.kind = 'relu_signed'
        if arm == 't1a_p0_8L_lr7':
            meta['peak_lr'] = 0.007
        elif arm == 't1a_p0_8L_init02':
            scale = math.sqrt(2 * 8)
            with torch.no_grad():
                for layer in net.layers:
                    layer.o.mul_(scale)
                    layer.down.mul_(scale)
            meta['init_std'] = 0.02
        meta.update(dim=64, layers=8, heads=4)
    elif arm == 't1a_p0_8L_scaleinv':
        net = Track1LM(arm, vocab, dim=64, layers=8, heads=4, length=128,
                       strict=False, semi=False, tied=(), strict_past=(),
                       attn_mode='rope', residual_mode='rms')
        meta.update(dim=64, layers=8, heads=4, attn_mode='rope', residual_mode='rms')
    elif arm == 't1b_nonneg_qk_all':
        net = Track1LM(arm, vocab, dim=64, layers=8, heads=4, length=128,
                       strict=True, tied=ALL_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=64, layers=8, heads=4, strict=True, tied_heads=list(ALL_HEADS),
                    strict_past_heads=list(ODD_HEADS), attn_mode='nonneg_alibi', residual_mode='rms_nonneg')
    elif arm == 't1b_nonneg_rolesplit':
        net = Track1LM(arm, vocab, dim=64, layers=8, heads=4, length=128,
                       strict=True, tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=64, layers=8, heads=4, strict=True, tied_heads=list(ODD_HEADS),
                    strict_past_heads=list(ODD_HEADS), attn_mode='nonneg_rolesplit', residual_mode='rms_nonneg')
    elif arm == 't1b_signed_rolesplit_rms':
        net = Track1LM(arm, vocab, dim=64, layers=8, heads=4, length=128,
                       strict=False, semi=False, tied=ODD_HEADS, strict_past=ODD_HEADS,
                       attn_mode='hybrid_rope_alibi', residual_mode='rms')
        meta.update(dim=64, layers=8, heads=4, tied_heads=list(ODD_HEADS),
                    strict_past_heads=list(ODD_HEADS), attn_mode='hybrid_rope_alibi', residual_mode='rms')
    elif arm == 't1b_semi_rolesplit_rms':
        net = Track1LM(arm, vocab, dim=64, layers=8, heads=4, length=128,
                       strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                       attn_mode='hybrid_rope_alibi', residual_mode='rms')
        meta.update(dim=64, layers=8, heads=4, semi=True, tied_heads=list(ODD_HEADS),
                    strict_past_heads=list(ODD_HEADS), attn_mode='hybrid_rope_alibi', residual_mode='rms')
    elif arm == 't1b_signed_rolesplit_std':
        net = Track1LM(arm, vocab, dim=64, layers=8, heads=4, length=128,
                       strict=False, semi=False, tied=ODD_HEADS, strict_past=ODD_HEADS,
                       attn_mode='hybrid_rope_alibi', residual_mode='std', init_std=0.02)
        meta.update(dim=64, layers=8, heads=4, tied_heads=list(ODD_HEADS),
                    strict_past_heads=list(ODD_HEADS), attn_mode='hybrid_rope_alibi', residual_mode='std',
                    init_std=0.02)
    elif arm == 't1b_semi_rolesplit_alibi':
        net = Track1LM(arm, vocab, dim=64, layers=8, heads=4, length=128,
                       strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                       attn_mode='all_alibi', residual_mode='rms')
        meta.update(dim=64, layers=8, heads=4, semi=True, tied_heads=list(ODD_HEADS),
                    strict_past_heads=list(ODD_HEADS), attn_mode='all_alibi', residual_mode='rms')
    else:
        raise ValueError(arm)

    meta['parameters'] = sum(p.numel() for p in net.parameters())
    return net, meta


def forward_query(net: nn.Module, ids: torch.Tensor, lengths: torch.Tensor):
    idx = torch.arange(len(ids), device=ids.device)
    if isinstance(net, Tiny):
        x = rms(net.embedding[ids])
        states = []
        for layer in net.layers:
            x, _ = layer(x)
            states.append(x)
        last = states[-1][idx, lengths - 1]
        logits = READ_SCALE * (unit(last) @ unit(net.read.T).T)
        return logits, last
    states, _ = net.encode(ids)
    last = states[-1][idx, lengths - 1]
    return net.logits(last), last


def learning_rate(step: int, peak_lr: float) -> float:
    progress = max(0, step - base.WARMUP) / (STEPS - base.WARMUP)
    return peak_lr * min(1.0, step / base.WARMUP) * (0.625 + 0.375 * math.cos(math.pi * progress))


def verify_model_constraints(net: nn.Module, strict: bool, semi: bool) -> None:
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError('Nonfinite weights')
    if strict and any(p.min() < 0 for p in net.parameters()):
        raise ValueError('Negative parameter in strict arm')
    if semi and any(layer.down.min() < 0 for layer in net.layers):
        raise ValueError('Negative down projection in semi arm')


def owner_cycle_prompts(rows: list[tuple[tuple[int, ...], int]]) -> tuple[list[tuple[tuple[int, ...], int]], list[int]]:
    """Cycle the 3 owners across clauses (o0,o1,o2) -> (o1,o2,o0), keeping nouns & query fixed.

    Returns (cycled_rows, orig_owner_clause_index).
    """
    dot = base.data.INDEX['.']
    cycled = []
    middle_pos = []
    for x, y in rows:
        # Split into 3 clauses ending with '.' plus query tail.
        stops = [i for i, tok in enumerate(x) if tok == dot]
        if len(stops) != 3:
            raise ValueError(f'Expected 3 clauses, got {len(stops)}')
        starts = [0, stops[0] + 1, stops[1] + 1]
        clauses = [list(x[s:e + 1]) for s, e in zip(starts, stops)]
        tail = list(x[stops[2] + 1:])
        query_owner = tail[-1]
        owners = [c[0] for c in clauses]
        nouns = [c[-2] for c in clauses]
        orig_idx = owners.index(query_owner)
        if nouns[orig_idx] != y:
            raise ValueError('Original owner-noun mismatch')
        # Cycle owners forward by 1: clause 0 gets o1, clause 1 gets o2, clause 2 gets o0.
        new_owners = [owners[1], owners[2], owners[0]]
        new_clauses = [[no] + c[1:] for no, c in zip(new_owners, clauses)]
        new_idx = new_owners.index(query_owner)
        new_x = tuple(tok for c in new_clauses for tok in c) + tuple(tail)
        cycled.append((new_x, nouns[new_idx]))
        middle_pos.append(orig_idx)
    return cycled, middle_pos


@torch.inference_mode()
def evaluate_all(net: nn.Module, val_batches: dict, strict: bool) -> dict:
    net.eval()
    scores = {}
    for n_key, frames in val_batches.items():
        n = int(n_key)
        scores[n_key] = {}
        for fname, batches in frames.items():
            hits = []
            for ids, lengths, y in batches:
                logits, _ = forward_query(net, ids, lengths)
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite logits in eval')
                if strict and logits.min() < 0:
                    raise ValueError('Negative logits in strict eval')
                hits.append(logits.argmax(-1) == y)
            correct = torch.cat(hits).reshape(-1, 2 * n)
            scores[n_key][fname] = dict(
                n_scenes=len(correct),
                scenes=int(correct.all(1).sum()),
                prompts=int(correct.numel()),
                correct=int(correct.sum()),
            )

    # Extra diagnostics on 3-owner brief: middle owner, owner cycle, L8 rank, top1 energy.
    brief_rows = base.data.heldout(3, mixed=True, split='val')['brief']
    cycled_rows, owner_pos = owner_cycle_prompts(brief_rows)
    orig_preds, orig_hits, state_list = [], [], []
    for ids, lengths, y in base.pack(brief_rows, 128):
        logits, last = forward_query(net, ids, lengths)
        preds = logits.argmax(-1)
        orig_preds.append(preds)
        orig_hits.append(preds == y)
        state_list.append(last.double())
    orig_preds = torch.cat(orig_preds)
    orig_hits = torch.cat(orig_hits)
    states = torch.cat(state_list, dim=0)
    geom = health.geometry(states.T @ states)

    cyc_preds, cyc_hits = [], []
    for ids, lengths, y in base.pack(cycled_rows, 128):
        logits, _ = forward_query(net, ids, lengths)
        preds = logits.argmax(-1)
        cyc_preds.append(preds)
        cyc_hits.append(preds == y)
    cyc_preds = torch.cat(cyc_preds)
    cyc_hits = torch.cat(cyc_hits)

    pos_t = torch.tensor(owner_pos)
    middle_hits = int(orig_hits[pos_t == 1].sum())
    middle_n = int((pos_t == 1).sum())
    both_prompts = orig_hits & cyc_hits
    changed = orig_preds != cyc_preds
    both_scenes = int(both_prompts.reshape(-1, 6).all(1).sum())

    # Check listed-item repetition (same answer across all 3 owners in an ordered story).
    ordered_preds = orig_preds.reshape(-1, 3)
    same_all3 = int(((ordered_preds[:, 0] == ordered_preds[:, 1]) &
                     (ordered_preds[:, 1] == ordered_preds[:, 2])).sum())
    distinct_all3 = int(sum(len(set(row.tolist())) == 3 for row in ordered_preds))

    diag = dict(
        middle_correct=middle_hits,
        middle_n=middle_n,
        cycle_changed=int(changed.sum()),
        cycle_both_prompts=int(both_prompts.sum()),
        cycle_both_scenes=both_scenes,
        same_all3_stories=same_all3,
        distinct_all3_stories=distinct_all3,
        total_ordered_stories=int(len(ordered_preds)),
        final_rank=geom['rank'],
        top1_energy=geom['top_energy'],
    )
    return dict(scores=scores, diag=diag)


def run_arm(arm: str, seed: int, steps: int = STEPS) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / f'{arm}_s{seed}.json'
    pt_path = OUT / f'{arm}_s{seed}.pt'
    if res_path.exists() and json.loads(res_path.read_text()).get('steps') == steps:
        print(f'[skip] {arm} seed={seed} already complete', flush=True)
        return json.loads(res_path.read_text())

    net, meta = build_arm(arm, seed)
    batches, train_sha = base.training(DATA_SEED)
    if train_sha != DATA_HASH or len(batches) != PASS:
        raise ValueError('Unexpected Track C training stream')
    val_batches, val_sha = base.validation()

    opt = torch.optim.AdamW(net.parameters(), lr=meta['peak_lr'], weight_decay=0.001)
    history = []
    start = time.monotonic()
    loss_sum, count = 0.0, 0
    mid_res = None

    for step in range(1, steps + 1):
        ids, lengths, y = batches[(step - 1) % PASS]
        lr = learning_rate(step, meta['peak_lr']) if steps == STEPS else (
            meta['peak_lr'] * min(1.0, step / max(1, min(base.WARMUP, steps // 5)))
        )
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        logits, _ = forward_query(net, ids, lengths)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if hasattr(net, 'constrain'):
            net.constrain()
        loss_sum += float(loss.item()) * len(y)
        count += len(y)
        if step in (1, 100, PASS, steps) or step % 500 == 0:
            rec = dict(step=step, ce=loss_sum / count, lr=lr, seconds=round(time.monotonic() - start, 2))
            history.append(rec)
            print(f'[{arm} s{seed}] step={step} ce={rec["ce"]:.4f} t={rec["seconds"]}s', flush=True)
            loss_sum, count = 0.0, 0
        if step == PASS and steps >= STEPS:
            mid_res = evaluate_all(net, val_batches, meta['strict'])
            net.train() if not isinstance(net, Tiny) else net.eval()
            print(f'[{arm} s{seed}] HALF 3_brief={mid_res["scores"]["3"]["brief"]["scenes"]}/450 '
                  f'rank={mid_res["diag"]["final_rank"]:.2f}', flush=True)

    verify_model_constraints(net, meta['strict'], meta['semi'])
    final_res = evaluate_all(net, val_batches, meta['strict'])
    elapsed = round(time.monotonic() - start, 2)
    scenes_3b = final_res['scores']['3']['brief']['scenes']
    out_obj = dict(
        meta=meta,
        steps=steps,
        data_seed=DATA_SEED,
        data_hash=train_sha,
        val_hash=val_sha,
        elapsed_seconds=elapsed,
        passed_gate=(scenes_3b >= GATE_SCENES),
        history=history,
        half=mid_res,
        final=final_res,
        torch=str(torch.__version__),
    )
    torch.save(dict(meta=meta, weights=net.state_dict()), pt_path)
    write_json(res_path, out_obj)
    print(f'[DONE {arm} s{seed}] 3_brief={scenes_3b}/450 '
          f'prompts={final_res["scores"]["3"]["brief"]["correct"]}/2700 '
          f'4_brief={final_res["scores"]["4"]["brief"]["scenes"]}/450 '
          f'both_scenes={final_res["diag"]["cycle_both_scenes"]}/450 '
          f'rank={final_res["diag"]["final_rank"]:.2f} '
          f'top1={final_res["diag"]["top1_energy"]:.3f} '
          f't={elapsed}s', flush=True)
    return out_obj


def aggregate_report() -> dict:
    records = []
    for p in sorted(OUT.glob('*.json')):
        if p.name == 'results.json':
            continue
        records.append(json.loads(p.read_text()))
    summary = dict(runs=records, count=len(records))
    write_json(OUT / 'results.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.report:
        summary = aggregate_report()
        print(f'Aggregated {summary["count"]} Track 1A/1B runs into {OUT / "results.json"}')
        return
    if not args.arm:
        raise SystemExit('--arm or --report required')
    run_arm(args.arm, args.seed, args.steps)


if __name__ == '__main__':
    main()
