"""Phase 0.5 Track C. Two passes through the same supervised training stream.

Every strict arm draws from a single named parameter bank. Only the selected
ties determine which tensors are used. Neither pass reads validation scores.
"""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import phase0_binding as base
from .network import weight
from .phase0_model import DecoderBlock, Phase0LM
from .progression import ROOT, RUNS, write_json

OUT = RUNS / 'phase05' / 'binding'
SEED = 101
DATA_SEED = 101
DATA_HASH = '9214553697fd1abef403ac003cfa07a728515b7307954a28a66c5e72685180d1'
PASS = 1561
STEPS = 2 * PASS
ALL = (0, 1, 2, 3)
# (heads whose key matrix equals its query matrix, tie output to V transpose)
DESIGNS = {'nonneg_asym': ((), False), 'qk_only': (ALL, False),
           'vo_only': ((), True), 'nonneg_cp': (ALL, True),
           'hybrid_03': ((0, 3), False), 'hybrid_12': ((1, 2), False)}
CONTROLS = ('true_transformer', 'semi_nonnegative')
KINDS = (*DESIGNS, *CONTROLS)


def fingerprint(bank):
    h = hashlib.sha256()
    for name, p in sorted(bank.items()):
        h.update(f'{name}/{tuple(p.shape)}/{p.dtype}'.encode())
        h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


class FactorBlock(DecoderBlock):
    """Reuse the Phase 0 strict forward and projection with independent ties.

    The original CP switch ties both paths. Here the general forward reads
    properties k and o, so each tie shares the actual optimization variable.
    Only free K columns and the optional output factor count as parameters.
    """
    def __init__(self, common, tied, tie_vo):
        nn.Module.__init__(self)
        self.kind, self.heads, self.mlp = common.kind, common.heads, common.mlp
        self.positive, self.cp = True, False
        self.q, self.v, self.up = common.q, common.v, common.up
        self.att_gate, self.mlp_gate = common.att_gate, common.mlp_gate
        self.tied = tied
        if len(tied) < self.heads:
            chunks = common.k.detach().chunk(self.heads, 1)
            self.free_k = nn.Parameter(torch.cat([x for j, x in enumerate(chunks) if j not in tied], 1))
        if not tie_vo:
            self.w = common.o

    @property
    def k(self):
        if not self.tied:
            return self.free_k
        if self.tied == ALL:
            return self.q
        free = iter(self.free_k.chunk(self.heads-len(self.tied), 1))
        return torch.cat([q if i in self.tied else next(free)
                          for i, q in enumerate(self.q.chunk(self.heads, 1))], 1)

    @property
    def o(self):
        # Both output factors get identical column projection before transpose.
        return (self.w if hasattr(self, 'w') else self.v).T


def build(kind):
    if kind not in KINDS:
        raise ValueError(kind)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        net = Phase0LM('nonneg_asym' if kind in DESIGNS else kind,
                       len(base.data.VOCAB), **base.SHAPE)
        if kind in DESIGNS:
            # Build all named tensors before drawing any arm-specific subset.
            # Phase 0 already uses .05 for q/k, but .04 for the value paths.
            for b in net.layers:
                b.v = weight(net.dim, net.dim, True, .05)
                b.o = weight(net.dim, net.dim, True, .05)
            net.constrain()
            net.bank_sha256 = fingerprint(net.state_dict())
            net.layers = nn.ModuleList(FactorBlock(b, *DESIGNS[kind]) for b in net.layers)
            net.kind = kind
        else:
            net.bank_sha256 = None
        return net


def learning_rate(step):
    if not 1 <= step <= STEPS:
        raise ValueError(step)
    progress = max(0, step-base.WARMUP)/(STEPS-base.WARMUP)
    return base.PEAK_LR * min(1., step/base.WARMUP) * (.625 + .375*math.cos(math.pi*progress))


def sources():
    return {**base.sources(), Path(__file__).name: base.digest(Path(__file__))}


def specification(kind, net):
    heads, vo = DESIGNS.get(kind, ((), False))
    return dict(kind=kind, seed=SEED, data_seed=DATA_SEED, shape=base.SHAPE,
                vocab=len(base.data.VOCAB), batch=base.BATCH,
                examples_per_pass=base.data.TRAIN_SIZE, inputs_per_pass=base.TRAIN_INPUTS,
                row_sha256=DATA_HASH, passes=2, steps=STEPS, peak_lr=base.PEAK_LR,
                warmup=base.WARMUP, qk_heads=list(heads), vo_tied=vo,
                strict=net.strict, attention_density=.05 if net.strict else None,
                parameters=sum(p.numel() for p in net.parameters()),
                bank_sha256=net.bank_sha256, initial_sha256=fingerprint(net.state_dict()),
                sources=sources(), torch=str(torch.__version__), threads=1)


def path(kind, step):
    return OUT/f'{kind}_{SEED}_{step}.pt'


@torch.no_grad()
def verify_weights(net):
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError('Nonfinite weights')
    if net.strict and any(p.min() < 0 for p in net.parameters()):
        raise ValueError('Negative strict weights')
    if net.kind == 'semi_nonnegative' and any(b.down.min() < 0 for b in net.layers):
        raise ValueError('Negative MLP output weights')


def load(kind, step):
    net = build(kind)
    spec = specification(kind, net)
    pt = path(kind, step)
    meta = json.loads(pt.with_suffix('.json').read_text())
    if meta.get('sha256') != base.digest(pt) or meta.get('spec') != spec:
        raise ValueError('Changed Track C source, specification or checkpoint')
    saved = torch.load(pt, map_location='cpu', weights_only=True)
    if meta != dict(saved['record'], sha256=meta['sha256']):
        raise ValueError('Checkpoint metadata mismatch')
    if (step not in (PASS, STEPS) or meta['history'][-1]['step'] != step
            or meta['examples'] != step//PASS*base.data.TRAIN_SIZE
            or meta['input_tokens'] != step//PASS*base.TRAIN_INPUTS):
        raise ValueError('Unexpected training budget')
    net.load_state_dict(saved['weights'])
    verify_weights(net)
    return net.eval(), meta, saved['optimizer']


def train(kind, batches, pinned):
    if sources() != pinned:
        raise ValueError('Training source changed during queue')
    if path(kind, STEPS).with_suffix('.json').exists():
        load(kind, STEPS)
        return
    net = build(kind)
    spec = specification(kind, net)
    opt = torch.optim.AdamW(net.parameters(), lr=base.PEAK_LR, weight_decay=.001)
    history, first, elapsed, seen, tokens = [], 0, 0., 0, 0
    if path(kind, PASS).with_suffix('.json').exists():
        final, meta, optimizer = load(kind, PASS)
        net.load_state_dict(final.state_dict())
        opt.load_state_dict(optimizer)
        history = meta['history']
        first, elapsed, seen, tokens = PASS, history[-1]['seconds'], meta['examples'], meta['input_tokens']
    start = time.monotonic()
    loss_sum = 0.
    batch_n = 0
    for step in range(first+1, STEPS+1):
        ids, lengths, y = batches[(step-1) % PASS]
        opt.param_groups[0]['lr'] = learning_rate(step)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(base.predict(net, ids, lengths), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        batch_n += len(y)
        seen += len(y)
        tokens += int(lengths.sum())
        loss_sum += loss.item()*len(y)
        if step in (1, 25, PASS, STEPS) or step % 250 == 0:
            history.append(dict(step=step, examples_in_interval=batch_n, ce=loss_sum/batch_n,
                                lr=learning_rate(step), seconds=elapsed + time.monotonic()-start))
            print(kind, history[-1], flush=True)
            write_json(OUT/f'{kind}_{SEED}.progress', history)
            loss_sum, batch_n = 0., 0
        if step in (PASS, STEPS):
            if sources() != pinned or (seen, tokens) != (step//PASS*base.data.TRAIN_SIZE,
                                                         step//PASS*base.TRAIN_INPUTS):
                raise ValueError('Source or budget mismatch')
            verify_weights(net)
            rec = dict(spec=spec, examples=seen, input_tokens=tokens, history=history)
            pt = path(kind, step)
            tmp = pt.with_suffix('.tmp')
            torch.save(dict(record=rec, weights=net.state_dict(),
                            optimizer=opt.state_dict() if step == PASS else None), tmp)
            tmp.replace(pt)
            write_json(pt.with_suffix('.json'), dict(rec, sha256=base.digest(pt)))
            load(kind, step)


def run(kinds):
    OUT.mkdir(exist_ok=True, parents=True)
    pinned = sources()
    batches, sha = base.training(DATA_SEED)
    if sha != DATA_HASH or len(batches) != PASS:
        raise ValueError('Unexpected training order')
    for kind in kinds:
        with (OUT/f'{kind}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(kind, batches, pinned)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kinds', choices=KINDS, nargs='+')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(parser.parse_args().kinds)
