"""Single-factor query/key tying experiment against the archived smoothed asym LM."""
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from curriculum.loader import IGNORE
from . import phase05_readout as readout
from . import phase0_train as base
from .progression import RUNS, write_json

OUT = RUNS / 'phase1' / 'strict'
KIND = 'nonneg_qk'
REFERENCE = ('nonneg_asym', 101, 'log1p_init', .03)
REFERENCE_SHA = 'f5b3abb3e6b76b704137b7e0471212b90d9102385fa0eb9f289dea0caeda4d35'
NAME = 'nonneg_qk_101'


def fingerprint(weights):
    h = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        if not name.endswith('.k'):
            h.update(f'{name}/{tuple(tensor.shape)}/{tensor.dtype}'.encode())
            h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def tie(net):
    """Keep every original random draw, then replace K by Q. O remains direct."""
    if net.kind != REFERENCE[0] or not net.strict:
        raise ValueError('Expected strict asymmetric decoder')
    before = fingerprint(net.state_dict())
    net.kind = KIND
    for block in net.layers:
        block.k = block.q
    if fingerprint(net.state_dict()) != before:
        raise ValueError('Changed an unrelated initial weight')
    validate(net)
    return net


def validate(net):
    base.validate(net)
    if (net.kind != KIND or not net.strict or not net.positive
            or any(p.min() < 0 for p in net.parameters())):
        raise ValueError('Invalid strict parameters')
    for block in net.layers:
        if (block.cp or not block.positive or block.k is not block.q
                or block.v.data_ptr() == block.o.data_ptr() or not block.q.requires_grad):
            raise ValueError('Expected Q=K and separate V and O')


def restore(net, weights):
    # load_state_dict copies keys in order. Disagreeing aliases would hide damage.
    for i in range(len(net.layers)):
        if not torch.equal(weights[f'layers.{i}.q'], weights[f'layers.{i}.k']):
            raise ValueError('Mismatched Q/K values')
    net.load_state_dict(weights, strict=True)
    validate(net)


def setup():
    _, ref = readout.load(*REFERENCE)
    if ref['sha256'] != REFERENCE_SHA:
        raise ValueError('Wrong asymmetric baseline')
    net = tie(readout.initialize(ref['spec']))
    spec = dict(ref['spec'], kind=KIND, tied='Q=K', reference_sha256=ref['sha256'],
                strict_source=base.digest(Path(__file__)),
                initial_non_k_sha256=fingerprint(net.state_dict()))
    if sum(p.numel() for p in net.parameters()) != ref['parameters'] - net.dim**2*len(net.layers):
        raise ValueError('Unexpected parameter count')
    return net, spec, ref


def schedule(history):
    return [(r['step'], r['targets'], r['lr']) for r in history]


def load():
    path = OUT / f'{NAME}.pt'
    net, spec, ref = setup()
    rec = json.loads(path.with_suffix('.json').read_text())
    if rec['spec'] != spec or rec['sha256'] != base.digest(path):
        raise ValueError('Stale source or checkpoint')
    state = torch.load(path, weights_only=True, map_location='cpu')
    if rec != dict(state['record'], sha256=rec['sha256']):
        raise ValueError('Strict training record mismatch')
    if (schedule(rec['history']) != schedule(ref['history'])
            or rec['parameters'] != sum(p.numel() for p in net.parameters())):
        raise ValueError('Different training budget or parameters')
    restore(net, state['weights'])
    if readout.bias_range(net) != rec['bias_range']:
        raise ValueError('Bias mismatch')
    return net.eval(), rec


def train():
    path = OUT / f'{NAME}.pt'
    if path.with_suffix('.json').is_file():
        load()
        print('Verified', path)
        return
    net, spec, ref = setup()
    opt = torch.optim.AdamW(net.parameters(), lr=spec['lr'], betas=(.9, .95),
                            weight_decay=.01, foreach=True)
    rows = base.data()
    resume = path.with_suffix('.resume.pt')
    first, seen, elapsed, history = 0, 0, 0., []
    if resume.is_file():
        saved = torch.load(resume, weights_only=True, map_location='cpu')
        if saved['spec'] != spec:
            raise ValueError('Changed inputs before resume')
        restore(net, saved['weights'])
        opt.load_state_dict(saved['optimizer'])
        history = saved['history']
        first, seen, elapsed = (history[-1][k] for k in ('step', 'targets', 'seconds'))
        if (not 0 < first < spec['steps'] or schedule(history) != schedule(ref['history'][:len(history)])
                or seen != sum(int((y != IGNORE).sum()) for _, y, _ in rows[:first])):
            raise ValueError('Unexpected resume budget')
    start = time.monotonic()
    for step, (x, y, _) in enumerate(rows[first:], first+1):
        lr = spec['lr'] * min(1., step/200) * (.55 + .45*math.cos(math.pi*step/spec['steps']))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        valid = y != IGNORE
        states, _ = net.encode(x)
        scores = net.logits(states[-1][valid])
        gold = y[valid]
        loss = F.cross_entropy(scores, gold, label_smoothing=spec['smoothing'])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        seen += gold.numel()
        if step in (1, 25, spec['steps']) or step % 250 == 0:
            seconds = elapsed + time.monotonic() - start
            history.append(dict(step=step, targets=seen, seconds=seconds, lr=lr,
                                train_objective=loss.item(), grad=grad.item(),
                                bias_range=readout.bias_range(net)))
            if schedule(history) != schedule(ref['history'][:len(history)]):
                raise ValueError('Unmatched schedule')
            write_json(path.with_suffix('.progress'), history)
            print(NAME, step, seen, round(seen/seconds), 'tok/s', round(loss.item(), 4), flush=True)
            if step % 1000 == 0 and step < spec['steps']:
                validate(net)
                base.save(resume, dict(spec=spec, weights=net.state_dict(),
                                       optimizer=opt.state_dict(), history=history))
    validate(net)
    if seen != spec['targets'] or len(rows) != spec['steps'] or spec != setup()[1]:
        raise ValueError('Training budget or provenance changed')
    rec = dict(spec=spec, parameters=sum(p.numel() for p in net.parameters()), history=history,
               bias_range=readout.bias_range(net))
    base.save(path, dict(record=rec, weights=net.state_dict()))
    write_json(path.with_suffix('.json'), dict(rec, sha256=base.digest(path)))
    load()
    resume.unlink(missing_ok=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / f'{NAME}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train()
