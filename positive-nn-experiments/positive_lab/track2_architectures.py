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
)


def _joint_rms(p: torch.Tensor, n: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    denom = torch.sqrt((p.square().mean(-1, keepdim=True) + n.square().mean(-1, keepdim=True)) * 0.5 + eps)
    return p / denom, n / denom


def _joint_unit(p: torch.Tensor, n: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    denom = torch.sqrt(p.square().sum(-1, keepdim=True) + n.square().sum(-1, keepdim=True) + eps)
    return p / denom, n / denom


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
    elif arm == 't2_nonneg_divgate':
        net = DivGateLM(vocab, dim=64, layers=layers, heads=4, d_ff=256, length=length,
                        tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=64, strict=True, family='strict_divgate')
    elif arm == 't2_nonneg_dualrail':
        net = DualRailLM(arm, vocab, d_rail=48, layers=layers, heads=4, d_ff_rail=128,
                         length=length, tied=(), strict_past=ODD_HEADS)
        meta.update(dim=96, d_rail=48, strict=True, family='strict_dualrail')
    elif arm == 't2_nonneg_dualrail_cp':
        net = DualRailLM(arm, vocab, d_rail=48, layers=layers, heads=4, d_ff_rail=128,
                         length=length, tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(dim=96, d_rail=48, strict=True, family='strict_dualrail_cp')
    else:
        raise ValueError(arm)

    meta['parameters'] = sum(p.numel() for p in net.parameters())
    return net, meta


def assert_effective_nonneg(net: nn.Module) -> None:
    """Verify every effective weight tensor (after softplus if used) is finite and >= 0."""
    for mod in net.modules():
        if isinstance(mod, PosColLinear):
            w = mod.effective_weight()
            if not torch.isfinite(w).all() or float(w.min()) < 0.0:
                raise ValueError('Negative or nonfinite PosColLinear weight')
        elif isinstance(mod, DualRailLinear):
            ws, wc = mod.effective_weights()
            if (not torch.isfinite(ws).all() or not torch.isfinite(wc).all()
                    or float(ws.min()) < 0.0 or float(wc.min()) < 0.0):
                raise ValueError('Negative or nonfinite DualRailLinear weight')
    if isinstance(net, TiedTrack1LM) and net.strict:
        for p in net.parameters():
            if not torch.isfinite(p).all() or float(p.min()) < 0.0:
                raise ValueError('Negative or nonfinite strict PGD parameter')
    if isinstance(net, TiedTrack1LM) and net.semi:
        for layer in net.layers:
            if not torch.isfinite(layer.down).all() or float(layer.down.min()) < 0.0:
                raise ValueError('Negative or nonfinite semi down weight')
    if isinstance(net, DivGateLM):
        e = net._emb()
        if not torch.isfinite(e).all() or float(e.min()) < 0.0:
            raise ValueError('Negative DivGateLM embedding')
    if isinstance(net, DualRailLM):
        ep, en = net._emb()
        if float(ep.min()) < 0.0 or float(en.min()) < 0.0:
            raise ValueError('Negative DualRailLM embedding')
