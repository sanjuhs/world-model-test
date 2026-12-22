"""Paired Phase 0.5 readout study on the exact Phase 0 training stream.

Cross frozen zero vs trainable log1p bias with 0 vs .03 label smoothing.
Reuse the two unmodified Phase 0 cells, including their provenance checks.
Only the training objective is smoothed. Scoring uses ordinary log likelihood.
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from curriculum.loader import IGNORE
from . import phase0_train as base
from .progression import RUNS, write_json

OUT = RUNS / 'phase05' / 'readout'
BIASES = ('no_bias', 'log1p_init')
SMOOTHING = (0., .03)
KINDS = base.STRICT


def path_for(kind, seed, bias, smoothing):
    if kind not in KINDS or bias not in BIASES or smoothing not in SMOOTHING:
        raise ValueError('Unknown readout cell')
    if bias == 'log1p_init' and smoothing == 0.:
        return base.OUT / f'{kind}_{seed}.pt'
    return OUT / f'{kind}_{seed}_{bias}_ls{round(100*smoothing):02d}.pt'


def specification(kind, seed, bias, smoothing):
    path = path_for(kind, seed, bias, smoothing)
    return dict(base.specification(kind, seed), bias=bias, smoothing=smoothing,
                reused_phase0=path.parent == base.OUT,
                readout_source=base.digest(Path(__file__)))


def initialize(spec):
    net = base.initialize(spec)
    if spec['bias'] == 'no_bias':
        net.bias.requires_grad_(False).zero_()
    return net


def bias_range(net):
    return [float(t) for t in torch.aminmax(net.bias.detach())]


def validate(net, spec):
    base.validate(net)
    if net.bias.requires_grad != (spec['bias'] == 'log1p_init'):
        raise ValueError('Unexpected bias trainability')
    if spec['bias'] == 'no_bias' and net.bias.count_nonzero():
        raise ValueError('Frozen bias is nonzero')


def load(kind, seed, bias, smoothing):
    """Load evaluated weights only after verifying the full budget and input hashes."""
    path = path_for(kind, seed, bias, smoothing)
    spec = specification(kind, seed, bias, smoothing)
    if spec['reused_phase0']:
        net, original = base.load(kind, seed)
        rec = dict(original, spec=spec, bias_range=bias_range(net),
                   trainable_parameters=original['parameters'])
    else:
        rec = json.loads(path.with_suffix('.json').read_text())
        if rec['spec'] != spec or rec['sha256'] != base.digest(path):
            raise ValueError('Changed readout configuration or checkpoint')
        state = torch.load(path, weights_only=True, map_location='cpu')
        if rec != dict(state['record'], sha256=rec['sha256']):
            raise ValueError('Training record differs from checkpoint')
        net = initialize(spec)
        net.load_state_dict(state['weights'])
        if rec['bias_range'] != bias_range(net):
            raise ValueError('Bias range mismatch')
    validate(net, spec)
    last = rec['history'][-1]
    if last['step'] != spec['steps'] or last['targets'] != spec['targets']:
        raise ValueError('Incomplete readout study')
    return net.eval(), rec


def train(kind, seed, bias, smoothing):
    cell = kind, seed, bias, smoothing
    path = path_for(*cell)
    if path.parent == base.OUT or path.is_file():
        _, rec = load(*cell)
        print('Verified', path, rec['sha256'], flush=True)
        return
    spec = specification(*cell)
    net = initialize(spec)
    validate(net, spec)
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),
                            lr=spec['lr'], betas=(.9, .95), weight_decay=.01, foreach=True)
    rows = base.data()
    resume = path.with_suffix('.resume.pt')
    first, seen, elapsed, history = 0, 0, 0., []
    if resume.is_file():
        saved = torch.load(resume, weights_only=True, map_location='cpu')
        if saved['spec'] != spec:
            raise ValueError('Readout inputs changed before resume')
        net.load_state_dict(saved['weights'])
        validate(net, spec)
        opt.load_state_dict(saved['optimizer'])
        history = saved['history']
        first, seen, elapsed = (history[-1][k] for k in ('step', 'targets', 'seconds'))
        if not 0 < first < spec['steps'] or seen != sum(
                int((y != IGNORE).sum()) for _, y, _ in rows[:first]):
            raise ValueError('Readout resume budget mismatch')
    start = time.monotonic()
    for step, (x, y, _) in enumerate(rows[first:], first+1):
        lr = spec['lr'] * min(1., step/200) * (.55 + .45*math.cos(math.pi*step/spec['steps']))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        valid = y != IGNORE
        states, _ = net.encode(x)
        scores = net.logits(states[-1][valid])
        gold = y[valid]
        loss = F.cross_entropy(scores, gold, label_smoothing=smoothing)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        seen += gold.numel()
        if step in (1, 25, spec['steps']) or step % 250 == 0:
            seconds = elapsed + time.monotonic() - start
            history.append(dict(step=step, targets=seen, seconds=seconds, lr=lr,
                                train_objective=loss.item(), grad=grad.item(),
                                bias_range=bias_range(net)))
            write_json(path.with_suffix('.progress'), history)
            print(path.stem, step, seen, round(seen/seconds), 'tok/s', round(loss.item(), 4), flush=True)
            if step % 1000 == 0 and step < spec['steps']:
                validate(net, spec)
                base.save(resume, dict(spec=spec, weights=net.state_dict(),
                                       optimizer=opt.state_dict(), history=history))
    validate(net, spec)
    if seen != spec['targets'] or len(rows) != spec['steps'] or spec != specification(*cell):
        raise ValueError('Readout budget or provenance changed')
    rec = dict(spec=spec, parameters=sum(p.numel() for p in net.parameters()), history=history,
               trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
               bias_range=bias_range(net))
    base.save(path, dict(record=rec, weights=net.state_dict()))
    write_json(path.with_suffix('.json'), dict(rec, sha256=base.digest(path)))
    load(*cell)
    resume.unlink(missing_ok=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('kind', choices=KINDS)
    cli.add_argument('bias', choices=BIASES)
    cli.add_argument('smoothing', type=float, choices=SMOOTHING)
    cli.add_argument('--seed', type=int, default=101)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    checkpoint = path_for(**vars(args))
    with (OUT / f'{checkpoint.stem}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(**vars(args))
