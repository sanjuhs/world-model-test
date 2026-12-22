"""Fixed-depth Phase 0 decoders, isolated from the original checkpoint classes.

The two strict arms share the same tied, competitive MLP. Only the attention
factorization changes. Negative distances in buffer construction, training
updates, cross-entropy and diagnostics are outside the positive forward graph.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .network import rms, unit, weight

STRICT = ('nonneg_asym', 'nonneg_cp')
KINDS = (*STRICT, 'true_transformer', 'semi_nonnegative')


def position_buffers(length, heads, head_dim, positive):
    pos = torch.arange(length)
    if positive:
        # Geometric ALiBi slopes. Even heads can attend to self, odd heads
        # read the strict past (at token 0 all heads fall back to self).
        slope = 2. ** (-torch.linspace(1., 8., heads))
        distance = pos[:, None] - pos[None, :]
        prior = torch.exp(-slope[:, None, None] * distance.clamp_min(0))
        past = distance[None] >= (torch.arange(heads) % 2)[:, None, None]
        past[:, 0, 0] = True
        return (prior * past,)
    angles = pos[:, None] * 10000. ** (-torch.arange(0, head_dim, 2) / head_dim)
    return tuple(torch.cat([f(angles)] * 2, dim=-1) for f in (torch.cos, torch.sin))


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def columns(p):
    p.clamp_(min=1e-6)
    p.div_(p.norm(dim=0, keepdim=True).clamp_min(1e-8))


class DecoderBlock(nn.Module):
    def __init__(self, kind, dim, heads, depth, mlp):
        super().__init__()
        self.kind, self.heads, self.mlp = kind, heads, mlp
        self.positive = kind in STRICT
        self.cp = kind == 'nonneg_cp'
        if self.positive:
            self.q = weight(dim, dim, True, .05)
            if self.cp:
                self.vo = weight(dim, dim, True, .04)
            else:
                self.k = weight(dim, dim, True, .05)
                self.v = weight(dim, dim, True, .04)
                self.o = weight(dim, dim, True, .04)
            self.up = weight(dim, dim*4, True, .06)
            self.att_gate = nn.Parameter(torch.full((dim,), .1))
            self.mlp_gate = nn.Parameter(torch.full((dim,), .1))
            if mlp == 'threshold':
                self.rho = nn.Parameter(torch.full((4*dim,), .25))
        else:
            self.norm1 = nn.RMSNorm(dim, eps=1e-6)
            self.norm2 = nn.RMSNorm(dim, eps=1e-6)
            def matrix(rows, cols, out=False):
                std = .02 / math.sqrt(2*depth) if out else .02
                return nn.Parameter(torch.randn(rows, cols)*std)
            self.q, self.k, self.v = [matrix(dim, dim) for _ in range(3)]
            self.o = matrix(dim, dim, True)
            self.up = matrix(dim, 4*dim)
            self.down = matrix(4*dim, dim, True)

    @torch.no_grad()
    def constrain(self):
        if self.positive:
            for p in self.parameters():
                if p.ndim == 2:
                    columns(p)
            self.att_gate.clamp_(0., 1.)
            self.mlp_gate.clamp_(0., 1.)
            if self.mlp == 'threshold':
                self.rho.clamp_(.1, .9)
        elif self.kind == 'semi_nonnegative':
            self.down.clamp_(min=0.)

    def forward(self, x, position, mean=None):
        n, t, d = x.shape

        def split(y):
            return y.view(n, t, self.heads, d // self.heads).transpose(1, 2)

        def merge(y):
            return y.transpose(1, 2).reshape(n, t, d)

        if self.positive:
            q = unit(split(x @ self.q))
            k = q if self.cp else unit(split(x @ self.k))
            # Scores are bounded by 12, so no signed max subtraction is needed.
            a = (12. * (q @ k.transpose(-2, -1))).exp() * position[0]
            a = a / a.sum(-1, keepdim=True)
            values = split(x @ (self.vo if self.cp else self.v))
            delta = merge(a @ values) @ (self.vo.T if self.cp else self.o)
            update = self.att_gate * rms(delta)
            if mean is not None:
                update = mean.expand_as(x)
            u = rms(x + update)
            # Unit input and unit columns make z a cosine at any width.
            z = unit(u) @ self.up
            if self.mlp == 'threshold':
                # The subtraction-based variant is outside strict arithmetic.
                h = F.relu(z - self.rho * self.up.norm(dim=0))
            else:
                groups = z.reshape(n, t, -1, 8).square().square()
                h = (groups / (.125**4 + groups.sum(-1, keepdim=True))).reshape_as(z)
            y = u + self.mlp_gate * rms(h @ self.up.T)
            # Suppress small channels smoothly without subtracting a mean.
            y = rms(y.square() / (.15 + y))
        else:
            v = self.norm1(x)
            q, k = [rotate(split(v @ w), *position) for w in (self.q, self.k)]
            mixed = F.scaled_dot_product_attention(q, k, split(v @ self.v), is_causal=True)
            a = None  # attention weights are not materialized by fused SDPA
            update = merge(mixed) @ self.o
            if mean is not None:
                update = mean.expand_as(x)
            u = x + update
            z = self.norm2(u) @ self.up
            h = F.gelu(z) if self.kind == 'true_transformer' else F.relu(z)
            y = u + h @ self.down
        return y, (h, a, update, y, u, z)


class Phase0LM(nn.Module):
    def __init__(self, kind, vocab, dim=64, layers=8, heads=None, length=128,
                 mlp='competition'):
        super().__init__()
        heads = dim//16 if heads is None else heads
        if (kind not in KINDS or heads < 1 or dim % (2*heads) or
                layers < 1 or length < 1 or vocab < 2):
            raise ValueError('Invalid Phase 0 architecture')
        if mlp not in ('competition', 'threshold') or (mlp == 'threshold' and kind not in STRICT):
            raise ValueError('Invalid MLP')
        self.kind, self.dim, self.vocab = kind, dim, vocab
        self.heads, self.length = heads, length
        self.positive = kind in STRICT
        self.strict = self.positive and mlp == 'competition'
        if self.positive:
            self.embedding = nn.Parameter(weight(dim, vocab, True, .1).detach().T.contiguous())
            self.read = weight(dim, vocab, True, .1)
            self.temperature = nn.Parameter(torch.ones(()))
        else:
            self.embedding = nn.Parameter(torch.randn(vocab, dim)*.02)
            self.read = nn.Parameter(torch.randn(dim, vocab)*.02)
            self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.bias = nn.Parameter(torch.zeros(vocab))
        self.layers = nn.ModuleList(DecoderBlock(kind, dim, heads, layers, mlp)
                                    for _ in range(layers))
        for i, buffer in enumerate(position_buffers(length, heads, dim//heads, self.positive)):
            self.register_buffer(f'pos{i}', buffer, persistent=False)
        self.constrain()

    @torch.no_grad()
    def constrain(self):
        if self.positive:
            columns(self.embedding.T)
            columns(self.read)
            self.bias.clamp_(min=0.)
            self.temperature.clamp_(.25, 5.)
        for layer in self.layers:
            layer.constrain()

    def encode(self, ids, means=None):
        t = ids.size(1)
        if t > self.length or t == 0:
            raise ValueError('Input outside configured context')
        if self.positive:
            position = (self.pos0[:, :t, :t],)
            x = rms(self.embedding[ids])
        else:
            position = (self.pos0[:t], self.pos1[:t])
            x = self.embedding[ids]
        states, traces = [], []
        for i, layer in enumerate(self.layers):
            x, trace = layer(x, position, None if means is None else means.get(i))
            states.append(x)
            traces.append(trace)
        return states, traces

    def logits(self, state):
        if self.positive:
            return (18.*self.temperature*unit(state)) @ self.read + self.bias
        return self.norm(state) @ self.read + self.bias

    def forward(self, ids):
        return self.logits(self.encode(ids)[0][-1])
