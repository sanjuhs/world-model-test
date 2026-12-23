"""Track 2: Zero-subtraction nonnegative architectures designed to break rank-1 cone collapse.

Six controlled tied-embedding, ALL-ALiBi, 6-layer architectures:
  1. t2_signed_relu      : Unconstrained signed ReLU Role-Split + RMS residuals (reference)
  2. t2_semi_down        : Semi-Nonnegative (down >= 0) Role-Split + RMS residuals (reference)
  3. t2_nonneg_phase0    : Additive-only PGD nonnegative, all-4 QK-tied (rank-collapse control)
  4. t2_nonneg_divgate   : Single-rail softplus nonnegative, convex-replacement residuals,
                           divisive inhibitory asymmetric MLP, Role-Split ALiBi attention
  5. t2_nonneg_dualrail  : Dual-rail opponent-channel nonnegative (x_p, x_n >= 0),
                           rational opponent attention, divisive opponent competition residuals
  6. t2_nonneg_dualrail_cp: Dual-rail nonnegative + QK-tied strict-past CP-match heads (1, 3)

Every strict arm has zero negative weights, zero negative activations, zero negative logits,
and zero subtraction anywhere in the forward pass.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .network import rms, unit
from .track1_binding import ALL_HEADS, ODD_HEADS, positive_prior
from .track1c_crack import TiedTrack1LM

ARMS = (
    't2_signed_relu',
    't2_semi_down',
    't2_nonneg_phase0',
    't2_nonneg_divgate',
    't2_nonneg_dualrail',
    't2_nonneg_dualrail_cp',
    't2_nonneg_phase0_s3',
    't2_nonneg_divgate_pgd',
    't2_nonneg_dualrail_pgd',
    't2_nonneg_dualrail_cp_pgd',
    't5_dualrail_cp_topk',
    't5_dualrail_cp_divwta',
)


def _joint_rms(p: torch.Tensor, n: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    denom = torch.sqrt((p.square().mean(-1, keepdim=True) + n.square().mean(-1, keepdim=True)) * 0.5 + eps)
    return p / denom, n / denom


def _joint_unit(p: torch.Tensor, n: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    denom = torch.sqrt(p.square().sum(-1, keepdim=True) + n.square().sum(-1, keepdim=True) + eps)
    return p / denom, n / denom


def _boltz_cmr(p: torch.Tensor, n: torch.Tensor, gamma: float = 4.0, cap: float = 8.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-subtraction, zero-log Boltzmann opponent common-mode rejection."""
    pr, nr = _joint_rms(p, n)
    ep = (gamma * pr.clamp_max(cap)).exp()
    en = (gamma * nr.clamp_max(cap)).exp()
    den = ep + en
    gp = ep / den
    gn = en / den
    return pr * (gp * gp), nr * (gn * gn)


def _sparse_pos_weight(in_d: int, out_d: int, density: float = 0.08) -> nn.Parameter:
    """Sparse nonnegative column-normalized weight matrix for unipolar MLP projection."""
    mask = torch.rand(in_d, out_d) < density
    w = torch.rand(in_d, out_d) * mask.float() + 1e-4
    w[torch.randint(in_d, (out_d,)), torch.arange(out_d)] += 0.4
    cn = w.norm(dim=0, keepdim=True).clamp_min(1e-8)
    return nn.Parameter((w / cn).contiguous())


class PosColLinear(nn.Module):
    """Smooth strictly positive column-normalized linear layer (no PGD dead weights)."""

    def __init__(self, in_d: int, out_d: int, init_shift: float = -1.5, init_std: float = 0.8):
        super().__init__()
        self.raw = nn.Parameter(torch.randn(in_d, out_d) * init_std + init_shift)

    def effective_weight(self) -> torch.Tensor:
        w = F.softplus(self.raw)
        return w / (w.norm(dim=0, keepdim=True) + 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.effective_weight()


class DualRailLinear(nn.Module):
    """Symmetric equivariant nonnegative dual-rail map: (x_p, x_n) -> (y_p, y_n) >= 0."""

    def __init__(self, in_d: int, out_d: int, shift_same: float = -0.8, shift_cross: float = -2.2):
        super().__init__()
        self.raw_same = nn.Parameter(torch.randn(in_d, out_d) * 0.7 + shift_same)
        self.raw_cross = nn.Parameter(torch.randn(in_d, out_d) * 0.7 + shift_cross)

    def effective_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        ws = F.softplus(self.raw_same)
        wc = F.softplus(self.raw_cross)
        col_norm = torch.sqrt(ws.square().sum(0, keepdim=True) + wc.square().sum(0, keepdim=True) + 1e-6)
        return ws / col_norm, wc / col_norm

    def forward(self, xp: torch.Tensor, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ws, wc = self.effective_weights()
        yp = xp @ ws + xn @ wc
        yn = xn @ ws + xp @ wc
        return yp, yn


class DivGateBlock(nn.Module):
    """Single-rail strictly nonnegative block with convex-replacement residuals and divisive inhibition."""

    def __init__(self, dim: int, heads: int, d_ff: int, tied: tuple[int, ...] = ODD_HEADS):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.tied = tuple(sorted(tied))
        self.q = PosColLinear(dim, dim)
        n_free = heads - len(self.tied)
        self.free_k = PosColLinear(dim, n_free * self.head_dim) if n_free > 0 else None
        self.v = PosColLinear(dim, dim)
        self.o = PosColLinear(dim, dim)
        # Convex-replacement residual gates (zero subtraction!).
        self.keep1 = PosColLinear(dim, dim, init_shift=-1.0)
        self.write1 = PosColLinear(dim, dim, init_shift=-1.8)
        self.keep2 = PosColLinear(dim, dim, init_shift=-1.0)
        self.write2 = PosColLinear(dim, dim, init_shift=-1.8)
        # Divisive inhibitory asymmetric MLP.
        self.w_up = PosColLinear(dim, d_ff, init_shift=-1.2)
        self.w_inh = PosColLinear(dim, d_ff, init_shift=-1.8)
        self.w_down = PosColLinear(d_ff, dim, init_shift=-1.2)

    def _keys(self, x_u: torch.Tensor) -> torch.Tensor:
        qw = self.q.effective_weight()
        if len(self.tied) == self.heads:
            return x_u @ qw
        free_w = self.free_k.effective_weight().chunk(self.heads - len(self.tied), dim=1)
        free_it = iter(free_w)
        q_chunks = qw.chunk(self.heads, dim=1)
        kw = torch.cat([q_chunks[h] if h in self.tied else next(free_it) for h in range(self.heads)], dim=1)
        return x_u @ kw

    def _k_weight(self) -> torch.Tensor:
        qw = self.q.effective_weight()
        if len(self.tied) == self.heads:
            return qw
        free_it = iter(self.free_k.effective_weight().chunk(self.heads - len(self.tied), dim=1))
        q_chunks = qw.chunk(self.heads, dim=1)
        return torch.cat([q_chunks[h] if h in self.tied else next(free_it) for h in range(self.heads)], dim=1)

    def forward(self, x: torch.Tensor, prior: torch.Tensor, mean_update: torch.Tensor | None = None):
        n, t, d = x.shape

        def split(y):
            return y.view(n, t, self.heads, self.head_dim).transpose(1, 2)

        def merge(y):
            return y.transpose(1, 2).reshape(n, t, d)

        q = unit(split(self.q(x)))
        k = unit(split(self._keys(x)))
        a = (12.0 * (q @ k.transpose(-2, -1))).exp() * prior[:, :t, :t]
        a = a / a.sum(-1, keepdim=True)
        delta = self.o(merge(a @ split(self.v(x))))
        att_update = rms(delta)
        if mean_update is not None:
            att_update = mean_update.expand_as(x)

        keep = self.keep1(unit(x)) + 1.0
        write = self.write1(unit(att_update)) + 0.1
        u = rms((keep / (keep + write)) * x + (write / (keep + write)) * att_update)

        uu = unit(u)
        e = self.w_up(uu)
        inh = self.w_inh(uu)
        h = (e * e * e) / (0.05 + e * e + inh * inh)
        mlp_out = rms(self.w_down(h))

        k2 = self.keep2(unit(u)) + 1.0
        w2 = self.write2(unit(mlp_out)) + 0.1
        y = rms((k2 / (k2 + w2)) * u + (w2 / (k2 + w2)) * mlp_out)
        return y, (h, a, att_update, y, u, e)


class DivGateLM(nn.Module):
    """Single-rail strictly nonnegative LM using softplus weights, convex residuals & divisive inhibition."""

    def __init__(self, vocab: int, dim: int = 64, layers: int = 6, heads: int = 4,
                 d_ff: int = 256, length: int = 128, tied: tuple[int, ...] = ODD_HEADS,
                 strict_past: tuple[int, ...] = ODD_HEADS):
        super().__init__()
        self.kind = 't2_nonneg_divgate'
        self.dim = dim
        self.vocab = vocab
        self.heads = heads
        self.length = length
        self.strict = True
        self.semi = False
        self.tied_emb = True
        self.tied = tuple(sorted(tied))
        self.strict_past = tuple(sorted(strict_past))
        self.raw_emb = nn.Parameter(torch.randn(vocab, dim) * 0.7 - 1.2)
        self.raw_temp = nn.Parameter(torch.tensor(0.55))
        self.raw_bias = nn.Parameter(torch.full((vocab,), -2.0))
        self.layers = nn.ModuleList(DivGateBlock(dim, heads, d_ff, tied=self.tied) for _ in range(layers))
        self.register_buffer('prior', positive_prior(length, heads, self.strict_past), persistent=False)

    def _emb(self) -> torch.Tensor:
        e = F.softplus(self.raw_emb)
        return e / (e.norm(dim=1, keepdim=True) + 1e-6)

    def constrain(self) -> None:
        # Smooth softplus parameterization enforces positivity automatically.
        pass

    def encode(self, ids: torch.Tensor, capture_attn: bool = False, means: dict | None = None):
        t = ids.size(1)
        x = rms(self._emb()[ids])
        states, traces = [], []
        for i, layer in enumerate(self.layers):
            mu = None if means is None else means.get(i)
            x, trace = layer(x, self.prior, mean_update=mu)
            states.append(x)
            traces.append(trace)
        return states, traces

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        return (18.0 * F.softplus(self.raw_temp) * unit(state)) @ self._emb().T + F.softplus(self.raw_bias)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode(ids)[0][-1])


class DualRailBlock(nn.Module):
    """Dual-rail strictly nonnegative block with rational opponent attention & divisive competition."""

    def __init__(self, d_rail: int, heads: int, d_ff_rail: int, tied: tuple[int, ...] = ()):
        super().__init__()
        self.d_rail = d_rail
        self.heads = heads
        self.head_dim = d_rail // heads
        self.tied = tuple(sorted(tied))
        self.q = DualRailLinear(d_rail, d_rail)
        n_free = heads - len(self.tied)
        self.free_k = DualRailLinear(d_rail, n_free * self.head_dim) if n_free > 0 else None
        self.v = DualRailLinear(d_rail, d_rail)
        self.o = DualRailLinear(d_rail, d_rail)
        self.att_gate = nn.Parameter(torch.full((d_rail,), -1.0))
        self.mlp_gate = nn.Parameter(torch.full((d_rail,), -1.0))
        self.up = DualRailLinear(d_rail, d_ff_rail)
        self.down = DualRailLinear(d_ff_rail, d_rail)

    def _k_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        qs, qc = self.q.effective_weights()
        if len(self.tied) == self.heads:
            return qs, qc
        if not self.tied:
            return self.free_k.effective_weights()
        fs, fc = self.free_k.effective_weights()
        fs_it = iter(fs.chunk(self.heads - len(self.tied), dim=1))
        fc_it = iter(fc.chunk(self.heads - len(self.tied), dim=1))
        qs_c = qs.chunk(self.heads, dim=1)
        qc_c = qc.chunk(self.heads, dim=1)
        ks = torch.cat([qs_c[h] if h in self.tied else next(fs_it) for h in range(self.heads)], dim=1)
        kc = torch.cat([qc_c[h] if h in self.tied else next(fc_it) for h in range(self.heads)], dim=1)
        return ks, kc

    def _opponent_compete(self, p: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        denom = 0.05 + p * p + n * n
        return (p * p * p) / denom, (n * n * n) / denom

    def forward(self, xp: torch.Tensor, xn: torch.Tensor, prior: torch.Tensor,
                mean_update: tuple[torch.Tensor, torch.Tensor] | None = None):
        b, t, dr = xp.shape

        def split(y):
            return y.view(b, t, self.heads, self.head_dim).transpose(1, 2)

        def merge(y):
            return y.transpose(1, 2).reshape(b, t, dr)

        qp, qn = self.q(xp, xn)
        ks, kc = self._k_weights()
        kp = xp @ ks + xn @ kc
        kn = xn @ ks + xp @ kc
        vp, vn = self.v(xp, xn)

        qp, qn = _joint_unit(split(qp), split(qn))
        kp, kn = _joint_unit(split(kp), split(kn))
        # Positive rational opponent similarity in (0, 1] with ZERO subtraction.
        agree = qp @ kp.transpose(-2, -1) + qn @ kn.transpose(-2, -1)
        oppose = qp @ kn.transpose(-2, -1) + qn @ kp.transpose(-2, -1)
        sim = (0.05 + agree) / (0.10 + agree + oppose)
        a = (14.0 * sim).exp() * prior[:, :t, :t]
        a = a / a.sum(-1, keepdim=True)

        mp = merge(a @ split(vp))
        mn = merge(a @ split(vn))
        att_p, att_n = self.o(mp, mn)
        att_p, att_n = _joint_rms(att_p, att_n)
        if mean_update is not None:
            att_p = mean_update[0].expand_as(xp)
            att_n = mean_update[1].expand_as(xn)

        ga = torch.sigmoid(self.att_gate)
        up = xp + ga * att_p
        un = xn + ga * att_n
        up, un = self._opponent_compete(up, un)
        up, un = _joint_rms(up, un)

        zp, zn = self.up(up, un)
        hp, hn = self._opponent_compete(zp, zn)
        mp2, mn2 = self.down(hp, hn)
        mp2, mn2 = _joint_rms(mp2, mn2)

        gm = torch.sigmoid(self.mlp_gate)
        yp = up + gm * mp2
        yn = un + gm * mn2
        yp, yn = self._opponent_compete(yp, yn)
        yp, yn = _joint_rms(yp, yn)

        # Concatenate rails into nonnegative trace tensors for unified diagnostics.
        h = torch.cat([hp, hn], dim=-1)
        u = torch.cat([up, un], dim=-1)
        y = torch.cat([yp, yn], dim=-1)
        att_u = torch.cat([att_p, att_n], dim=-1)
        z = torch.cat([zp, zn], dim=-1)
        return yp, yn, (h, a, att_u, y, u, z)


class DualRailLM(nn.Module):
    """Dual-rail strictly nonnegative LM (zero negatives, zero subtraction in forward pass)."""

    def __init__(self, kind: str, vocab: int, d_rail: int = 48, layers: int = 6, heads: int = 4,
                 d_ff_rail: int = 128, length: int = 128, tied: tuple[int, ...] = (),
                 strict_past: tuple[int, ...] = ()):
        super().__init__()
        self.kind = kind
        self.d_rail = d_rail
        self.dim = 2 * d_rail
        self.vocab = vocab
        self.heads = heads
        self.length = length
        self.strict = True
        self.semi = False
        self.tied_emb = True
        self.tied = tuple(sorted(tied))
        self.strict_past = tuple(sorted(strict_past))
        self.raw_emb_p = nn.Parameter(torch.randn(vocab, d_rail) * 0.7 - 1.2)
        self.raw_emb_n = nn.Parameter(torch.randn(vocab, d_rail) * 0.7 - 1.2)
        self.raw_temp = nn.Parameter(torch.tensor(0.55))
        self.raw_bias = nn.Parameter(torch.full((vocab,), -2.0))
        self.layers = nn.ModuleList(DualRailBlock(d_rail, heads, d_ff_rail, tied=self.tied) for _ in range(layers))
        self.register_buffer('prior', positive_prior(length, heads, self.strict_past), persistent=False)

    def _emb(self) -> tuple[torch.Tensor, torch.Tensor]:
        ep = F.softplus(self.raw_emb_p)
        en = F.softplus(self.raw_emb_n)
        return _joint_unit(ep, en)

    def constrain(self) -> None:
        pass

    def encode(self, ids: torch.Tensor, capture_attn: bool = False, means: dict | None = None):
        ep, en = self._emb()
        xp, xn = _joint_rms(ep[ids], en[ids])
        states, traces = [], []
        for i, layer in enumerate(self.layers):
            mu = None
            if means is not None and i in means:
                m = means[i]
                mu = (m[..., :self.d_rail], m[..., self.d_rail:])
            xp, xn, trace = layer(xp, xn, self.prior, mean_update=mu)
            states.append(torch.cat([xp, xn], dim=-1))
            traces.append(trace)
        return states, traces

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        ep, en = self._emb()
        sp, sn = _joint_unit(state[..., :self.d_rail], state[..., self.d_rail:])
        return (18.0 * F.softplus(self.raw_temp)) * (sp @ ep.T + sn @ en.T) + F.softplus(self.raw_bias)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode(ids)[0][-1])


def _pgd_col_norm_(p: torch.Tensor) -> None:
    p.clamp_(min=1e-6)
    p.div_(p.norm(dim=0, keepdim=True).clamp_min(1e-8))


def _disjoint_dual_weight(in_d: int, out_d: int, d_same: float = 0.08, d_cross: float = 0.04) -> tuple[nn.Parameter, nn.Parameter]:
    """Sparse orthogonal positive initialization: w_same and w_cross occupy disjoint masks."""
    m_same = (torch.rand(in_d, out_d) < d_same)
    w_same = torch.rand(in_d, out_d) * m_same.float() + 1e-4
    w_same[torch.randint(in_d, (out_d,)), torch.arange(out_d)] += 0.4
    m_cross = (torch.rand(in_d, out_d) < d_cross) & (w_same <= 1e-3)
    w_cross = torch.rand(in_d, out_d) * m_cross.float() + 1e-5
    cn = torch.sqrt(w_same.square().sum(0, keepdim=True) + w_cross.square().sum(0, keepdim=True) + 1e-8)
    return nn.Parameter((w_same / cn).contiguous()), nn.Parameter((w_cross / cn).contiguous())


def _disjoint_dual_emb(vocab: int, d_rail: int) -> tuple[nn.Parameter, nn.Parameter]:
    """Assign each coordinate per token row exclusively to either p or n rail at init."""
    side = torch.rand(vocab, d_rail) < 0.5
    sparse = torch.rand(vocab, d_rail) < 0.18
    ep = torch.rand(vocab, d_rail) * (side & sparse).float() + 1e-5
    en = torch.rand(vocab, d_rail) * ((~side) & sparse).float() + 1e-5
    # Guarantee 2 strong orthogonal peaks per token.
    rows = torch.arange(vocab)
    p_idx = torch.randint(0, d_rail, (vocab,))
    n_idx = (p_idx + torch.randint(1, d_rail, (vocab,))) % d_rail
    ep[rows, p_idx] += 0.4
    en[rows, n_idx] += 0.4
    rn = torch.sqrt(ep.square().sum(1, keepdim=True) + en.square().sum(1, keepdim=True) + 1e-8)
    return nn.Parameter((ep / rn).contiguous()), nn.Parameter((en / rn).contiguous())


class PGDDivGateBlock(nn.Module):
    """Fast PGD strictly nonnegative block: convex-replacement residual + divisive inhibition MLP."""

    def __init__(self, dim: int, heads: int, d_ff: int, tied: tuple[int, ...] = ODD_HEADS, density: float = 0.06):
        super().__init__()
        from .network import weight
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.tied = tuple(sorted(tied))
        self.q = weight(dim, dim, True, density)
        n_free = heads - len(self.tied)
        self.free_k = weight(dim, n_free * self.head_dim, True, density) if n_free > 0 else None
        self.v = weight(dim, dim, True, density)
        self.o = weight(dim, dim, True, density)
        self.keep1 = weight(dim, dim, True, density)
        self.write1 = weight(dim, dim, True, density)
        self.keep2 = weight(dim, dim, True, density)
        self.write2 = weight(dim, dim, True, density)
        self.w_up = weight(dim, d_ff, True, density)
        self.w_inh = weight(dim, d_ff, True, density)
        self.w_down = weight(d_ff, dim, True, density)

    def _k_weight(self) -> torch.Tensor:
        if len(self.tied) == self.heads:
            return self.q
        if not self.tied:
            return self.free_k
        free_it = iter(self.free_k.chunk(self.heads - len(self.tied), dim=1))
        q_chunks = self.q.chunk(self.heads, dim=1)
        return torch.cat([q_chunks[h] if h in self.tied else next(free_it) for h in range(self.heads)], dim=1)

    @torch.no_grad()
    def constrain(self) -> None:
        for p in self.parameters():
            if p.ndim == 2:
                _pgd_col_norm_(p)

    def forward(self, x: torch.Tensor, prior: torch.Tensor, mean_update: torch.Tensor | None = None):
        n, t, d = x.shape

        def split(y):
            return y.view(n, t, self.heads, self.head_dim).transpose(1, 2)

        def merge(y):
            return y.transpose(1, 2).reshape(n, t, d)

        q = unit(split(x @ self.q))
        k = unit(split(x @ self._k_weight()))
        a = (12.0 * (q @ k.transpose(-2, -1))).exp() * prior[:, :t, :t]
        a = a / a.sum(-1, keepdim=True)
        att_update = rms(merge(a @ split(x @ self.v)) @ self.o)
        if mean_update is not None:
            att_update = mean_update.expand_as(x)

        keep = unit(x) @ self.keep1 + 1.0
        write = unit(att_update) @ self.write1 + 0.1
        u = rms((keep / (keep + write)) * x + (write / (keep + write)) * att_update)

        uu = unit(u)
        e = uu @ self.w_up
        inh = uu @ self.w_inh
        h = (e * e * e) / (0.05 + e * e + inh * inh)
        mlp_out = rms(h @ self.w_down)

        k2 = unit(u) @ self.keep2 + 1.0
        w2 = unit(mlp_out) @ self.write2 + 0.1
        y = rms((k2 / (k2 + w2)) * u + (w2 / (k2 + w2)) * mlp_out)
        return y, (h, a, att_update, y, u, e)


class PGDDivGateLM(nn.Module):
    """Fast PGD single-rail zero-subtraction strictly nonnegative LM."""

    def __init__(self, vocab: int, dim: int = 64, layers: int = 6, heads: int = 4,
                 d_ff: int = 256, length: int = 128, tied: tuple[int, ...] = ODD_HEADS,
                 strict_past: tuple[int, ...] = ODD_HEADS, temp_max: float = 2.0):
        super().__init__()
        from .network import weight
        self.kind = 't2_nonneg_divgate_pgd'
        self.dim = dim
        self.vocab = vocab
        self.heads = heads
        self.length = length
        self.strict = True
        self.semi = False
        self.tied_emb = True
        self.temp_max = temp_max
        self.tied = tuple(sorted(tied))
        self.strict_past = tuple(sorted(strict_past))
        self.embedding = nn.Parameter(weight(dim, vocab, True, 0.12).detach().T.contiguous())
        self.temperature = nn.Parameter(torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.layers = nn.ModuleList(PGDDivGateBlock(dim, heads, d_ff, tied=self.tied) for _ in range(layers))
        self.register_buffer('prior', positive_prior(length, heads, self.strict_past), persistent=False)
        self.constrain()

    @torch.no_grad()
    def constrain(self) -> None:
        _pgd_col_norm_(self.embedding.T)
        self.temperature.clamp_(0.25, self.temp_max)
        self.bias.clamp_(min=0.0)
        for layer in self.layers:
            layer.constrain()

    def encode(self, ids: torch.Tensor, capture_attn: bool = False, means: dict | None = None):
        x = rms(self.embedding[ids])
        states, traces = [], []
        for i, layer in enumerate(self.layers):
            mu = None if means is None else means.get(i)
            x, trace = layer(x, self.prior, mean_update=mu)
            states.append(x)
            traces.append(trace)
        return states, traces

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        return (18.0 * self.temperature * unit(state)) @ self.embedding.T + self.bias

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode(ids)[0][-1])


class PGDDualRailBlock(nn.Module):
    """Fast sparse-disjoint PGD dual-rail block with rational opponent attention & divisive competition."""

    def __init__(self, d_rail: int, heads: int, d_ff_rail: int, tied: tuple[int, ...] = (),
                 mlp_sparsity: str = 'none', mlp_topk: int = 24, mlp_group: int = 16,
                 attn_scale: float = 14.0, sim_eps: float = 0.05, compete_eps: float = 0.05,
                 attn_mode: str = 'rational'):
        super().__init__()
        if mlp_sparsity not in ('none', 'topk', 'divwta'):
            raise ValueError(f'Unknown mlp_sparsity: {mlp_sparsity}')
        if attn_mode not in ('rational', 'exp_ratio'):
            raise ValueError(f'Unknown attn_mode: {attn_mode}')
        self.d_rail = d_rail
        self.heads = heads
        self.head_dim = d_rail // heads
        self.tied = tuple(sorted(tied))
        self.mlp_sparsity = mlp_sparsity
        self.mlp_topk = mlp_topk
        self.mlp_group = mlp_group
        self.attn_scale = float(attn_scale)
        self.sim_eps = float(sim_eps)
        self.compete_eps = float(compete_eps)
        self.attn_mode = attn_mode
        self.qs, self.qc = _disjoint_dual_weight(d_rail, d_rail)
        n_free = heads - len(self.tied)
        if n_free > 0:
            self.fks, self.fkc = _disjoint_dual_weight(d_rail, n_free * self.head_dim)
        self.vs, self.vc = _disjoint_dual_weight(d_rail, d_rail)
        self.os, self.oc = _disjoint_dual_weight(d_rail, d_rail)
        self.ups, self.upc = _disjoint_dual_weight(d_rail, d_ff_rail)
        self.downs, self.downc = _disjoint_dual_weight(d_ff_rail, d_rail)
        self.att_gate = nn.Parameter(torch.full((d_rail,), 0.35))
        self.mlp_gate = nn.Parameter(torch.full((d_rail,), 0.35))

    def _k_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.tied) == self.heads:
            return self.qs, self.qc
        if not self.tied:
            return self.fks, self.fkc
        fs_it = iter(self.fks.chunk(self.heads - len(self.tied), dim=1))
        fc_it = iter(self.fkc.chunk(self.heads - len(self.tied), dim=1))
        qs_c = self.qs.chunk(self.heads, dim=1)
        qc_c = self.qc.chunk(self.heads, dim=1)
        ks = torch.cat([qs_c[h] if h in self.tied else next(fs_it) for h in range(self.heads)], dim=1)
        kc = torch.cat([qc_c[h] if h in self.tied else next(fc_it) for h in range(self.heads)], dim=1)
        return ks, kc

    @torch.no_grad()
    def _norm_pair_(self, ws: torch.Tensor, wc: torch.Tensor) -> None:
        ws.clamp_(min=1e-6)
        wc.clamp_(min=1e-6)
        cn = torch.sqrt(ws.square().sum(0, keepdim=True) + wc.square().sum(0, keepdim=True)).clamp_min(1e-8)
        ws.div_(cn)
        wc.div_(cn)

    @torch.no_grad()
    def constrain(self) -> None:
        self._norm_pair_(self.qs, self.qc)
        if hasattr(self, 'fks'):
            self._norm_pair_(self.fks, self.fkc)
        self._norm_pair_(self.vs, self.vc)
        self._norm_pair_(self.os, self.oc)
        self._norm_pair_(self.ups, self.upc)
        self._norm_pair_(self.downs, self.downc)
        self.att_gate.clamp_(0.05, 1.0)
        self.mlp_gate.clamp_(0.05, 1.0)

    def _compete(self, p: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        denom = self.compete_eps + p * p + n * n
        return (p * p * p) / denom, (n * n * n) / denom

    def _mlp_activate(self, zp: torch.Tensor, zn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hp, hn = self._compete(zp, zn)
        if self.mlp_sparsity == 'none':
            return hp, hn
        if self.mlp_sparsity == 'topk':
            h_cat = torch.cat([hp, hn], dim=-1)
            vals, idx = torch.topk(h_cat, k=min(self.mlp_topk, h_cat.size(-1)), dim=-1)
            h_sp = torch.zeros_like(h_cat).scatter_(-1, idx, vals)
            d = hp.size(-1)
            return h_sp[..., :d], h_sp[..., d:]
        if self.mlp_sparsity == 'divwta':
            h_cat = torch.cat([hp, hn], dim=-1)
            if h_cat.size(-1) % self.mlp_group != 0:
                raise ValueError(f'divwta width {h_cat.size(-1)} not divisible by mlp_group {self.mlp_group}')
            g = h_cat.reshape(*h_cat.shape[:-1], -1, self.mlp_group)
            g4 = g.square().square()
            h_sp = ((g4 * g) / (1e-6 + g4.sum(dim=-1, keepdim=True))).reshape_as(h_cat)
            d = hp.size(-1)
            return h_sp[..., :d], h_sp[..., d:]
        raise ValueError(f'Unknown mlp_sparsity: {self.mlp_sparsity}')

    def forward(self, xp: torch.Tensor, xn: torch.Tensor, prior: torch.Tensor,
                mean_update: tuple[torch.Tensor, torch.Tensor] | None = None):
        b, t, dr = xp.shape

        def split(y):
            return y.view(b, t, self.heads, self.head_dim).transpose(1, 2)

        def merge(y):
            return y.transpose(1, 2).reshape(b, t, dr)

        qp = xp @ self.qs + xn @ self.qc
        qn = xn @ self.qs + xp @ self.qc
        ks, kc = self._k_weights()
        kp = xp @ ks + xn @ kc
        kn = xn @ ks + xp @ kc
        vp = xp @ self.vs + xn @ self.vc
        vn = xn @ self.vs + xp @ self.vc

        qp, qn = _joint_unit(split(qp), split(qn))
        kp, kn = _joint_unit(split(kp), split(kn))
        agree = qp @ kp.transpose(-2, -1) + qn @ kn.transpose(-2, -1)
        oppose = qp @ kn.transpose(-2, -1) + qn @ kp.transpose(-2, -1)
        if self.attn_mode == 'exp_ratio':
            a = ((self.attn_scale * agree).exp() / (self.attn_scale * oppose).exp()) * prior[:, :t, :t]
            a = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
        else:
            sim = (self.sim_eps + agree) / (2.0 * self.sim_eps + agree + oppose)
            a = (self.attn_scale * sim).exp() * prior[:, :t, :t]
            a = a / a.sum(-1, keepdim=True)

        mp = merge(a @ split(vp))
        mn = merge(a @ split(vn))
        att_p, att_n = _joint_rms(mp @ self.os + mn @ self.oc, mn @ self.os + mp @ self.oc)
        if mean_update is not None:
            att_p = mean_update[0].expand_as(xp)
            att_n = mean_update[1].expand_as(xn)

        up, un = self._compete(xp + self.att_gate * att_p, xn + self.att_gate * att_n)
        up, un = _joint_rms(up, un)

        zp = up @ self.ups + un @ self.upc
        zn = un @ self.ups + up @ self.upc
        hp, hn = self._mlp_activate(zp, zn)
        mp2, mn2 = _joint_rms(hp @ self.downs + hn @ self.downc, hn @ self.downs + hp @ self.downc)

        yp, yn = self._compete(up + self.mlp_gate * mp2, un + self.mlp_gate * mn2)
        yp, yn = _joint_rms(yp, yn)

        return yp, yn, (torch.cat([hp, hn], -1), a, torch.cat([att_p, att_n], -1),
                        torch.cat([yp, yn], -1), torch.cat([up, un], -1), torch.cat([zp, zn], -1))


class PGDDualRailLM(nn.Module):
    """Fast sparse-disjoint PGD dual-rail strictly nonnegative LM."""

    def __init__(self, kind: str, vocab: int, d_rail: int = 48, layers: int = 6, heads: int = 4,
                 d_ff_rail: int = 128, length: int = 128, tied: tuple[int, ...] = (),
                 strict_past: tuple[int, ...] = ODD_HEADS, temp_max: float = 2.0,
                 mlp_sparsity: str = 'none', mlp_topk: int = 24, mlp_group: int = 16,
                 attn_scale: float = 14.0, sim_eps: float = 0.05, compete_eps: float = 0.05,
                 attn_mode: str = 'rational'):
        super().__init__()
        if attn_mode not in ('rational', 'exp_ratio'):
            raise ValueError(f'Unknown attn_mode: {attn_mode}')
        self.kind = kind
        self.d_rail = d_rail
        self.dim = 2 * d_rail
        self.vocab = vocab
        self.heads = heads
        self.length = length
        self.strict = True
        self.semi = False
        self.tied_emb = True
        self.temp_max = temp_max
        self.tied = tuple(sorted(tied))
        self.strict_past = tuple(sorted(strict_past))
        self.mlp_sparsity = mlp_sparsity
        self.mlp_topk = mlp_topk
        self.mlp_group = mlp_group
        self.attn_scale = float(attn_scale)
        self.sim_eps = float(sim_eps)
        self.compete_eps = float(compete_eps)
        self.attn_mode = attn_mode
        self.emb_p, self.emb_n = _disjoint_dual_emb(vocab, d_rail)
        self.temperature = nn.Parameter(torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.layers = nn.ModuleList(
            PGDDualRailBlock(d_rail, heads, d_ff_rail, tied=self.tied,
                             mlp_sparsity=mlp_sparsity, mlp_topk=mlp_topk, mlp_group=mlp_group,
                             attn_scale=attn_scale, sim_eps=sim_eps, compete_eps=compete_eps,
                             attn_mode=attn_mode)
            for _ in range(layers)
        )
        self.register_buffer('prior', positive_prior(length, heads, self.strict_past), persistent=False)
        self.constrain()

    @torch.no_grad()
    def constrain(self) -> None:
        self.emb_p.clamp_(min=1e-6)
        self.emb_n.clamp_(min=1e-6)
        rn = torch.sqrt(self.emb_p.square().sum(1, keepdim=True) + self.emb_n.square().sum(1, keepdim=True)).clamp_min(1e-8)
        self.emb_p.div_(rn)
        self.emb_n.div_(rn)
        self.temperature.clamp_(0.25, self.temp_max)
        self.bias.clamp_(min=0.0)
        for layer in self.layers:
            layer.constrain()

    def encode(self, ids: torch.Tensor, capture_attn: bool = False, means: dict | None = None):
        xp, xn = _joint_rms(self.emb_p[ids], self.emb_n[ids])
        states, traces = [], []
        for i, layer in enumerate(self.layers):
            mu = None
            if means is not None and i in means:
                m = means[i]
                mu = (m[..., :self.d_rail], m[..., self.d_rail:])
            xp, xn, trace = layer(xp, xn, self.prior, mean_update=mu)
            states.append(torch.cat([xp, xn], -1))
            traces.append(trace)
        return states, traces

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        sp, sn = _joint_unit(state[..., :self.d_rail], state[..., self.d_rail:])
        return (18.0 * self.temperature) * (sp @ self.emb_p.T + sn @ self.emb_n.T) + self.bias

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode(ids)[0][-1])


class PGDCleanRailBlock(nn.Module):
    """Strict zero-subtraction dual-rail block with Boltzmann CMR and sparse thresholded MLP."""

    def __init__(self, d_rail: int, heads: int, d_ff: int, tied: tuple[int, ...] = (),
                 mlp_mode: str = 'unipolar', attn_scale: float = 12.0,
                 cmr_gamma: float = 4.0, mlp_gamma: float = 6.0):
        super().__init__()
        if mlp_mode not in ('unipolar', 'bipolar'):
            raise ValueError(f'Unknown mlp_mode: {mlp_mode}')
        self.d_rail = d_rail
        self.heads = heads
        self.head_dim = d_rail // heads
        self.tied = tuple(sorted(tied))
        self.mlp_mode = mlp_mode
        self.attn_scale = float(attn_scale)
        self.cmr_gamma = float(cmr_gamma)
        self.mlp_gamma = float(mlp_gamma)
        self.qs, self.qc = _disjoint_dual_weight(d_rail, d_rail)
        self.n_free = sum(1 for h in range(heads) if h not in self.tied)
        if self.n_free > 0:
            self.fks, self.fkc = _disjoint_dual_weight(d_rail, self.n_free * self.head_dim)
        self.vs, self.vc = _disjoint_dual_weight(d_rail, d_rail)
        self.os, self.oc = _disjoint_dual_weight(d_rail, d_rail)
        self.ups, self.upc = _disjoint_dual_weight(d_rail, d_ff)
        self.b_inh = nn.Parameter(torch.full((d_ff,), 0.25))
        if mlp_mode == 'unipolar':
            self.w_down = _sparse_pos_weight(d_ff, d_rail, density=0.08)
        else:
            self.downs, self.downc = _disjoint_dual_weight(d_ff, d_rail)
        self.att_gate = nn.Parameter(torch.full((d_rail,), 0.50))
        self.mlp_gate = nn.Parameter(torch.full((d_rail,), 0.35))

    def _k_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.tied) == self.heads:
            return self.qs, self.qc
        if not self.tied:
            return self.fks, self.fkc
        fs_it = iter(self.fks.chunk(self.n_free, dim=1))
        fc_it = iter(self.fkc.chunk(self.n_free, dim=1))
        qs_c = self.qs.chunk(self.heads, dim=1)
        qc_c = self.qc.chunk(self.heads, dim=1)
        ks = torch.cat([qs_c[h] if h in self.tied else next(fs_it) for h in range(self.heads)], dim=1)
        kc = torch.cat([qc_c[h] if h in self.tied else next(fc_it) for h in range(self.heads)], dim=1)
        return ks, kc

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
        if hasattr(self, 'fks'):
            self._norm_pair_(self.fks, self.fkc)
        self._norm_pair_(self.vs, self.vc)
        self._norm_pair_(self.os, self.oc)
        self._norm_pair_(self.ups, self.upc)
        if self.mlp_mode == 'unipolar':
            self.w_down.clamp_(min=0.0)
            self.w_down.div_(self.w_down.norm(dim=0, keepdim=True).clamp_min(1e-8))
        else:
            self._norm_pair_(self.downs, self.downc)
        self.b_inh.clamp_(0.0, 4.0)
        self.att_gate.clamp_(0.20, 1.0)
        self.mlp_gate.clamp_(0.15, 1.0)

    def forward(self, xp: torch.Tensor, xn: torch.Tensor, prior: torch.Tensor,
                mean_update: tuple[torch.Tensor, torch.Tensor] | None = None,
                layer_scale: float = 1.0, mlp_mask: torch.Tensor | None = None):
        b, t, dr = xp.shape

        def split(y):
            return y.view(b, t, self.heads, self.head_dim).transpose(1, 2)

        def merge(y):
            return y.transpose(1, 2).reshape(b, t, dr)

        qp_raw = xp @ self.qs + xn @ self.qc
        qn_raw = xn @ self.qs + xp @ self.qc
        ks, kc = self._k_weights()
        kp_raw = xp @ ks + xn @ kc
        kn_raw = xn @ ks + xp @ kc
        vp = xp @ self.vs + xn @ self.vc
        vn = xn @ self.vs + xp @ self.vc

        qp_c, qn_c = _boltz_cmr(qp_raw, qn_raw, self.cmr_gamma)
        kp_c, kn_c = _boltz_cmr(kp_raw, kn_raw, self.cmr_gamma)
        qp, qn = _joint_unit(split(qp_c), split(qn_c))
        kp, kn = _joint_unit(split(kp_c), split(kn_c))
        agree = qp @ kp.transpose(-2, -1) + qn @ kn.transpose(-2, -1)
        oppose = qp @ kn.transpose(-2, -1) + qn @ kp.transpose(-2, -1)
        a = ((self.attn_scale * agree).exp() / (self.attn_scale * oppose).exp()) * prior[:, :t, :t]
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-30)

        mp = merge(a @ split(vp))
        mn = merge(a @ split(vn))
        att_p, att_n = _boltz_cmr(mp @ self.os + mn @ self.oc, mn @ self.os + mp @ self.oc, self.cmr_gamma)
        att_p, att_n = _joint_rms(att_p, att_n)
        if mean_update is not None:
            att_p = mean_update[0].expand_as(xp)
            att_n = mean_update[1].expand_as(xn)

        sc = float(layer_scale)
        up, un = _boltz_cmr(xp + (self.att_gate * sc) * att_p, xn + (self.att_gate * sc) * att_n, self.cmr_gamma)
        up, un = _joint_rms(up, un)

        ze = up @ self.ups + un @ self.upc
        zi = un @ self.ups + up @ self.upc
        zer, zir = _joint_rms(ze, zi)
        zit = zir + self.b_inh
        ee = (self.mlp_gamma * zer.clamp_max(8.0)).exp()
        ei = (self.mlp_gamma * zit.clamp_max(8.0)).exp()
        g_mlp = ee / (ee + ei)
        h = zer * (g_mlp * g_mlp)
        h_eff = h if mlp_mask is None else (h * mlp_mask)

        if self.mlp_mode == 'unipolar':
            mp2 = rms(h_eff @ self.w_down)
            yp, yn = _boltz_cmr(up + (self.mlp_gate * sc) * mp2, un, self.cmr_gamma)
            yp, yn = _joint_rms(yp, yn)
        else:
            mp2, mn2 = _boltz_cmr(h_eff @ self.downs, h_eff @ self.downc, self.cmr_gamma)
            mp2, mn2 = _joint_rms(mp2, mn2)
            yp, yn = _boltz_cmr(up + (self.mlp_gate * sc) * mp2, un + (self.mlp_gate * sc) * mn2, self.cmr_gamma)
            yp, yn = _joint_rms(yp, yn)

        return yp, yn, (h, a, torch.cat([att_p, att_n], -1),
                        torch.cat([yp, yn], -1), torch.cat([up, un], -1), torch.cat([ze, zi], -1))


class PGDCleanRailLM(nn.Module):
    """Strict zero-subtraction, zero-log CleanRail LM with divisive opponent readout."""

    def __init__(self, kind: str, vocab: int, d_rail: int = 128, layers: int = 8, heads: int = 8,
                 d_ff: int = 512, length: int = 128, tied: tuple[int, ...] = (),
                 strict_past: tuple[int, ...] = ODD_HEADS, temp_max: float = 2.0,
                 mlp_mode: str = 'unipolar', read_eps: float = 0.5,
                 attn_scale: float = 12.0, cmr_gamma: float = 4.0, mlp_gamma: float = 6.0):
        super().__init__()
        if mlp_mode not in ('unipolar', 'bipolar'):
            raise ValueError(f'Unknown mlp_mode: {mlp_mode}')
        self.kind = kind
        self.d_rail = d_rail
        self.dim = 2 * d_rail
        self.vocab = vocab
        self.heads = heads
        self.length = length
        self.strict = True
        self.semi = False
        self.tied_emb = True
        self.temp_max = temp_max
        self.tied = tuple(sorted(tied))
        self.strict_past = tuple(sorted(strict_past))
        self.mlp_mode = mlp_mode
        self.read_eps = float(read_eps)
        self.attn_scale = float(attn_scale)
        self.cmr_gamma = float(cmr_gamma)
        self.mlp_gamma = float(mlp_gamma)
        self.emb_p, self.emb_n = _disjoint_dual_emb(vocab, d_rail)
        self.temperature = nn.Parameter(torch.ones(()))
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.layers = nn.ModuleList(
            PGDCleanRailBlock(d_rail, heads, d_ff, tied=self.tied,
                              mlp_mode=mlp_mode, attn_scale=attn_scale,
                              cmr_gamma=cmr_gamma, mlp_gamma=mlp_gamma)
            for _ in range(layers)
        )
        self.register_buffer('prior', positive_prior(length, heads, self.strict_past), persistent=False)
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

    def encode(self, ids: torch.Tensor, capture_attn: bool = False, means: dict | None = None):
        xp, xn = _joint_rms(self.emb_p[ids], self.emb_n[ids])
        states, traces = [], []
        for i, layer in enumerate(self.layers):
            mu = None
            if means is not None and i in means:
                m = means[i]
                mu = (m[..., :self.d_rail], m[..., self.d_rail:])
            xp, xn, trace = layer(xp, xn, self.prior, mean_update=mu)
            states.append(torch.cat([xp, xn], -1))
            traces.append(trace)
        return states, traces

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        sp, sn = _joint_unit(state[..., :self.d_rail], state[..., self.d_rail:])
        agree = sp @ self.emb_p.T + sn @ self.emb_n.T
        oppose = sp @ self.emb_n.T + sn @ self.emb_p.T
        return (18.0 * self.temperature) * (agree / (self.read_eps + oppose)) + self.bias

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits(self.encode(ids)[0][-1])


class CappedTempTiedLM(TiedTrack1LM):
    """TiedTrack1LM with temperature clamped to [0.25, 2.0] for smoothing-controlled comparison."""

    @torch.no_grad()
    def constrain(self) -> None:
        super().constrain()
        if self.strict:
            self.temperature.clamp_(0.25, 2.0)


def build_arm(arm: str, seed: int, vocab: int = 2048, length: int = 128, layers: int = 6):
    if arm not in ARMS:
        raise ValueError(f'Unknown Track 2 arm: {arm}')
    torch.manual_seed(seed)
    meta = dict(arm=arm, seed=seed, vocab=vocab, length=length, layers=layers,
                heads=4, strict=False, semi=False, tied_emb=True)

    if arm == 't2_signed_relu':
        net = TiedTrack1LM(arm, vocab, dim=64, layers=layers, heads=4, length=length,
                           strict=False, semi=False, tied=ODD_HEADS, strict_past=ODD_HEADS,
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=64, family='signed')
    elif arm == 't2_semi_down':
        net = TiedTrack1LM(arm, vocab, dim=64, layers=layers, heads=4, length=length,
                           strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                           attn_mode='all_alibi', residual_mode='rms', tied_emb=True)
        meta.update(dim=64, semi=True, family='semi')
    elif arm == 't2_nonneg_phase0':
        net = TiedTrack1LM(arm, vocab, dim=64, layers=layers, heads=4, length=length,
                           strict=True, semi=False, tied=ALL_HEADS, strict_past=ODD_HEADS,
                           tied_emb=True)
        meta.update(dim=64, strict=True, family='strict_additive')
    elif arm == 't2_nonneg_phase0_s3':
        net = CappedTempTiedLM(arm, vocab, dim=64, layers=layers, heads=4, length=length,
                               strict=True, semi=False, tied=ALL_HEADS, strict_past=ODD_HEADS,
                               tied_emb=True)
        meta.update(dim=64, strict=True, family='strict_additive_s3', smoothing=0.03)
    elif arm == 't2_nonneg_divgate':
        net = DivGateLM(vocab, dim=64, layers=layers, heads=4, d_ff=256, length=length,
                        tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=64, strict=True, family='strict_divgate')
    elif arm == 't2_nonneg_divgate_pgd':
        net = PGDDivGateLM(vocab, dim=64, layers=layers, heads=4, d_ff=256, length=length,
                           tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=64, strict=True, family='strict_divgate_pgd', smoothing=0.03)
    elif arm == 't2_nonneg_dualrail':
        net = DualRailLM(arm, vocab, d_rail=48, layers=layers, heads=4, d_ff_rail=128,
                         length=length, tied=(), strict_past=ODD_HEADS)
        meta.update(dim=96, d_rail=48, strict=True, family='strict_dualrail')
    elif arm == 't2_nonneg_dualrail_cp':
        net = DualRailLM(arm, vocab, d_rail=48, layers=layers, heads=4, d_ff_rail=128,
                         length=length, tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=96, d_rail=48, strict=True, family='strict_dualrail_cp')
    elif arm == 't2_nonneg_dualrail_pgd':
        net = PGDDualRailLM(arm, vocab, d_rail=48, layers=layers, heads=4, d_ff_rail=128,
                            length=length, tied=(), strict_past=ODD_HEADS)
        meta.update(dim=96, d_rail=48, strict=True, family='strict_dualrail_pgd', smoothing=0.03)
    elif arm == 't2_nonneg_dualrail_cp_pgd':
        net = PGDDualRailLM(arm, vocab, d_rail=48, layers=layers, heads=4, d_ff_rail=128,
                            length=length, tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=96, d_rail=48, strict=True, family='strict_dualrail_cp_pgd', smoothing=0.03)
    elif arm == 't5_dualrail_cp_topk':
        net = PGDDualRailLM(arm, vocab, d_rail=48, layers=layers, heads=4, d_ff_rail=128,
                            length=length, tied=ODD_HEADS, strict_past=ODD_HEADS,
                            mlp_sparsity='topk', mlp_topk=24)
        meta.update(dim=96, d_rail=48, strict=True, family='strict_dualrail_cp_topk',
                    smoothing=0.03, mlp_sparsity='topk', mlp_topk=24)
    elif arm == 't5_dualrail_cp_divwta':
        net = PGDDualRailLM(arm, vocab, d_rail=48, layers=layers, heads=4, d_ff_rail=128,
                            length=length, tied=ODD_HEADS, strict_past=ODD_HEADS,
                            mlp_sparsity='divwta', mlp_group=16)
        meta.update(dim=96, d_rail=48, strict=True, family='strict_dualrail_cp_divwta',
                    smoothing=0.03, mlp_sparsity='divwta', mlp_group=16)
    else:
        raise ValueError(arm)

    meta['parameters'] = sum(p.numel() for p in net.parameters())
    return net, meta


def assert_effective_nonneg(net: nn.Module) -> None:
    """Verify every effective weight tensor is finite and >= 0 (detached to avoid grad warnings)."""
    for mod in net.modules():
        if isinstance(mod, PosColLinear):
            w = mod.effective_weight().detach()
            if not torch.isfinite(w).all() or float(w.min()) < 0.0:
                raise ValueError('Negative or nonfinite PosColLinear weight')
        elif isinstance(mod, DualRailLinear):
            ws, wc = mod.effective_weights()
            ws, wc = ws.detach(), wc.detach()
            if (not torch.isfinite(ws).all() or not torch.isfinite(wc).all()
                    or float(ws.min()) < 0.0 or float(wc.min()) < 0.0):
                raise ValueError('Negative or nonfinite DualRailLinear weight')
    if isinstance(net, (PGDDivGateLM, PGDDualRailLM, PGDCleanRailLM)) or (isinstance(net, TiedTrack1LM) and net.strict):
        for p in net.parameters():
            pd = p.detach()
            if not torch.isfinite(pd).all() or float(pd.min()) < 0.0:
                raise ValueError('Negative or nonfinite strict PGD parameter')
    if isinstance(net, TiedTrack1LM) and net.semi:
        for layer in net.layers:
            dd = layer.down.detach()
            if not torch.isfinite(dd).all() or float(dd.min()) < 0.0:
                raise ValueError('Negative or nonfinite semi down weight')
    if isinstance(net, DivGateLM):
        e = net._emb().detach()
        if not torch.isfinite(e).all() or float(e.min()) < 0.0:
            raise ValueError('Negative DivGateLM embedding')
    if isinstance(net, DualRailLM):
        ep, en = net._emb()
        if float(ep.detach().min()) < 0.0 or float(en.detach().min()) < 0.0:
            raise ValueError('Negative DualRailLM embedding')
