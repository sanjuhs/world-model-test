"""Signed ReLU binding controls, trained from scratch on the Track C batches."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import phase05_binding as track
from .network import unit
from .phase0_model import DecoderBlock
from .progression import RUNS, write_json

base = track.base
OUT = RUNS / 'phase15' / 'binding'
KINDS = ('relu_signed', 'relu_cosine', 'relu_hybrid')
SCALE = 12.


def alibi(length, heads):
    pos = torch.arange(length)
    distance = pos[:, None] - pos[None, :]
    slopes = 2. ** (-torch.linspace(1., 8., heads))
    bias = -slopes[:, None, None] * distance
    return bias.masked_fill(distance < 0, -torch.inf)


class CosineBlock(DecoderBlock):
    """Preserve signed ReLU tensors and residuals, replacing attention scores."""
    def __init__(self, original, bias, tied):
        nn.Module.__init__(self)
        self.kind, self.heads, self.mlp = original.kind, original.heads, original.mlp
        self.positive, self.cp = False, False
        self.tied = tied
        self.norm1, self.norm2 = original.norm1, original.norm2
        self.q = original.q
        if tied:
            columns = original.k.detach().chunk(self.heads, dim=1)
            self.k = nn.Parameter(torch.cat([w for j, w in enumerate(columns) if j not in tied], 1))
        else:
            self.k = original.k
        self.v, self.o, self.up, self.down = original.v, original.o, original.up, original.down
        self.register_buffer('bias', bias, persistent=False)

    def keys(self):
        if not self.tied:
            return self.k
        free = iter(self.k.chunk(self.heads - len(self.tied), dim=1))
        return torch.cat([q if j in self.tied else next(free)
                          for j, q in enumerate(self.q.chunk(self.heads, 1))], 1)

    def forward(self, x, position, mean=None):
        # The signed decoder supplies RoPE buffers. This path never reads them.
        n, t, d = x.shape
        v = self.norm1(x)

        def project(w):
            return (v @ w).view(n, t, self.heads, d // self.heads).transpose(1, 2)

        q, k = unit(project(self.q)), unit(project(self.keys()))
        mixed = F.scaled_dot_product_attention(q, k, project(self.v),
                                               attn_mask=self.bias[:, :t, :t], scale=SCALE)
        update = mixed.transpose(1, 2).reshape(n, t, d) @ self.o
        if mean is not None:
            update = mean.expand_as(x)
        u = x + update
        z = self.norm2(u) @ self.up
        h = F.relu(z)
        y = u + h @ self.down
        return y, (h, None, update, y, u, z)


def build(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    net = track.build('true_transformer')
    net.bank_sha256 = track.fingerprint(net.state_dict())
    net.kind = kind
    for layer in net.layers:
        layer.kind = kind  # Phase 0 signed block uses GELU only for true_transformer.
    if kind != 'relu_signed':
        bias = alibi(net.length, net.heads)
        for i, layer in enumerate(net.layers):
            tied = ((0, 3), (1, 2))[i % 2] if kind == 'relu_hybrid' else ()
            net.layers[i] = CosineBlock(layer, bias, tied)
    return net


def sources():
    files = (Path(__file__), OUT/'PROTOCOL.md')
    return {**track.sources(), **{p.name: base.digest(p) for p in files}}


def specification(kind, net):
    spec = track.specification(kind, net)
    del spec['qk_heads']
    cosine = kind != 'relu_signed'
    return dict(spec, sources=sources(), activation='relu', self_visible=True,
                position='alibi' if cosine else 'rope', cosine=cosine,
                score_scale=SCALE if cosine else (net.dim // net.heads)**-.5,
                tied_by_layer=[list(getattr(b, 'tied', ())) for b in net.layers],
                objective='answer_ce', weight_decay=.001, gradient_norm_cap=1.)


def path(kind, step):
    if kind not in KINDS or step not in (track.PASS, track.STEPS):
        raise ValueError((kind, step))
    return OUT/f'{kind}_{track.SEED}_{step}.pt'


def load(kind, step):
    pt = path(kind, step)
    net = build(kind)
    meta = json.loads(pt.with_suffix('.json').read_text())
    if meta.get('sha256') != base.digest(pt) or meta.get('spec') != specification(kind, net):
        raise ValueError('Changed binding checkpoint or specification')
    saved = torch.load(pt, map_location='cpu', weights_only=True)
    if meta != dict(saved['record'], sha256=meta['sha256']):
        raise ValueError('Checkpoint record mismatch')
    if (meta['history'][-1]['step'] != step
            or meta['examples'] != step//track.PASS * base.data.TRAIN_SIZE
            or meta['input_tokens'] != step//track.PASS * base.TRAIN_INPUTS):
        raise ValueError('Unexpected training budget')
    net.load_state_dict(saved['weights'])
    track.verify_weights(net)
    return net.eval(), meta, saved['optimizer']


def train(kind):
    if path(kind, track.STEPS).with_suffix('.json').exists():
        load(kind, track.STEPS)
        return
    net = build(kind)
    spec = specification(kind, net)
    batches, sha = base.training(track.DATA_SEED)
    if sha != track.DATA_HASH or len(batches) != track.PASS:
        raise ValueError('Unexpected training order')
    opt = torch.optim.AdamW(net.parameters(), lr=base.PEAK_LR, weight_decay=.001)
    history, seen, tokens, elapsed = [], 0, 0, 0.
    if path(kind, track.PASS).with_suffix('.json').exists():
        half, meta, optimizer = load(kind, track.PASS)
        net.load_state_dict(half.state_dict())
        opt.load_state_dict(optimizer)
        history, seen, tokens = meta['history'], meta['examples'], meta['input_tokens']
        elapsed = history[-1]['seconds']
    start = time.monotonic()
    total, n = 0., 0
    for step in range((track.PASS if history else 0)+1, track.STEPS+1):
        ids, lengths, labels = batches[(step-1) % track.PASS]
        opt.param_groups[0]['lr'] = track.learning_rate(step)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(base.predict(net, ids, lengths), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        seen += len(labels)
        tokens += int(lengths.sum())
        n += len(labels)
        total += loss.item()*len(labels)
        if step in (1, 25, track.PASS, track.STEPS) or step % 250 == 0:
            history.append(dict(step=step, examples_in_interval=n, ce=total/n,
                                lr=track.learning_rate(step), seconds=elapsed+time.monotonic()-start))
            print(kind, history[-1], flush=True)
            write_json(OUT/f'{kind}_{track.SEED}.progress', history)
            n, total = 0, 0.
        if step in (track.PASS, track.STEPS):
            if spec['sources'] != sources():
                raise ValueError('Training inputs changed')
            track.verify_weights(net)
            rec = dict(spec=spec, examples=seen, input_tokens=tokens, history=history)
            pt = path(kind, step)
            tmp = pt.with_suffix('.tmp')
            torch.save(dict(record=rec, weights=net.state_dict(),
                            optimizer=opt.state_dict() if step == track.PASS else None), tmp)
            tmp.replace(pt)
            write_json(pt.with_suffix('.json'), dict(rec, sha256=base.digest(pt)))
            load(kind, step)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kinds', choices=KINDS, nargs='+')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for name in parser.parse_args().kinds:
        with (OUT/f'{name}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(name)
