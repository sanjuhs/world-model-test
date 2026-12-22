"""Small causal networks. A and C have signed threshold intermediates.
B uses nonnegative model arithmetic, including a zero-valued causal mask.
The loss, gradients, optimizer and diagnostics are outside this contract.
"""
import math
import torch
from torch import nn


def rms(x):
    return x / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


def unit(x):
    return x / torch.sqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


def weight(rows, cols, positive, density=.12):
    if positive:
        w = torch.rand(rows, cols) * (torch.rand(rows, cols) < density)
        w += .0001
        # At least one strong input per output feature.
        w[torch.randint(rows, (cols,)), torch.arange(cols)] += .4
    else:
        w = torch.randn(rows, cols)
    return nn.Parameter(unit(w.T).T.contiguous())


class Block(nn.Module):
    def __init__(self, dim, heads, length, kind):
        super().__init__()
        self.kind, self.heads = kind, heads
        self.positive, self.cp = kind != 'signed', kind == 'C'
        assert dim % heads == 0 and (2*dim) % 8 == 0
        self.q = weight(dim, dim, self.positive)
        if self.cp:
            self.vo = weight(dim, 2*dim, True)
        else:
            self.k = weight(dim, dim, self.positive)
            self.v = weight(dim, dim, self.positive)
            self.o = weight(dim, dim, self.positive)
        self.up = weight(dim, (5 if self.cp else 2)*dim, self.positive)
        if not self.cp:
            self.down = weight(2*dim, dim, self.positive)
        # A learned positive distance bias for each head. C's raw QK kernel
        # has CP structure before this bias and the causal mask are applied.
        self.bias = nn.Parameter(torch.ones(heads, length))
        pos = torch.arange(length)
        self.register_buffer('distance', (pos[:,None]-pos[None,:]).abs())
        mask = torch.tril(torch.ones(length, length), diagonal=-1)
        mask[0,0] = 1
        self.register_buffer('mask',mask)
        self.register_buffer('threshold', torch.zeros(self.up.shape[1]))
        self.register_buffer('calibrated', torch.tensor(False))

    @torch.no_grad()
    def project(self):
        if self.positive:
            for name,p in self.named_parameters():
                if name == 'bias':
                    p.clamp_(.001, 4.)
                else:
                    # Maintain finite, positive incoming column norms. A
                    # clamped zero matrix must never disable an entire path.
                    p.clamp_(min=1.e-5)
                    p.div_(p.norm(dim=0,keepdim=True).clamp_min(1.e-8))

    def forward(self, x, ablate=None, no_attention=False):
        n,t,d = x.shape
        def heads(v):
            return v.view(n,t,self.heads,d//self.heads).transpose(1,2)
        q = unit(heads(x@self.q))
        k = q if self.cp else unit(heads(x@self.k))
        scores = 12. * (q @ k.transpose(-2,-1))
        logits = scores + 4. * self.bias[:, self.distance[:t,:t]]
        a = logits.exp() * self.mask[:t,:t]
        a = a / a.sum(dim=-1, keepdim=True)
        values = heads(x if self.cp else x@self.v)
        mixed = (a@values).transpose(1,2).reshape(n,t,d)
        delta = (mixed@self.vo)@self.vo.T if self.cp else mixed@self.o
        att_update = rms(delta)
        u = rms(x + (0. if no_attention else 1.) * att_update)
        z = u @ self.up
        if self.kind in ('A','C'):
            # Calibrate from training data only. ReLU sees a fixed threshold
            # on evaluation. Each factor column is compared with its own scale.
            if self.training:
                with torch.no_grad():
                    self.threshold.lerp_(z.detach().mean((0,1)), .08 if self.calibrated else 1.)
                    self.calibrated.fill_(True)
            h = torch.relu(z - self.threshold.detach().clone())
        elif self.kind == 'B':
            groups = z.reshape(n,t,-1,8).square()
            h = (groups / (.5 + groups.sum(-1,keepdim=True))).reshape(n,t,-1)
        else:
            h = torch.relu(z)
        if ablate is not None:
            h = h * ablate
        out = h @ (self.up.T if self.cp else self.down)
        y = rms(u + .35*rms(out))
        return y, (h,a,att_update,y,u,z)


class Tiny(nn.Module):
    def __init__(self, kind, vocab, length=14, dim=48, layers=2, heads=2):
        super().__init__()
        if kind not in ('A','B','C','signed'):
            raise ValueError(kind)
        self.kind, self.vocab, self.dim = kind,vocab,dim
        self.embedding = nn.Parameter(weight(dim,vocab,kind!='signed',.16).detach().T.contiguous())
        self.read = weight(dim,vocab,kind!='signed',.16)
        self.layers = nn.ModuleList([Block(dim,heads,length,kind) for _ in range(layers)])
        self.project()

    @torch.no_grad()
    def project(self):
        if self.kind!='signed':
            for p in (self.embedding.T,self.read):
                p.clamp_(min=1e-5)
                p.div_(p.norm(dim=0,keepdim=True).clamp_min(1e-8))
            for layer in self.layers:
                layer.project()

    def forward(self, ids, *, masks=None, no_attention=False, all_tokens=False):
        x = rms(self.embedding[ids])
        traces, exits = [], []
        for i, layer in enumerate(self.layers):
            x,trace = layer(x, None if masks is None else masks[i], no_attention)
            traces.append(trace)
            # Identical normalized output head used by every exit.
            exits.append(18.*(unit(x if all_tokens else x[:,-1]) @ unit(self.read.T).T))
        return exits, traces
