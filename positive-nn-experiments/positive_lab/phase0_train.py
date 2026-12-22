"""Train a matched seed of Phase 0. No width, depth, or token scaling switches."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from curriculum import loader
from . import controls, progression as p
from .phase0_model import KINDS, STRICT, Phase0LM

OUT = p.RUNS / 'phase0'
SCHEDULE = p.RUNS / 'mixed64' / 'schedule.json'
INDEX = '63dc7fb428595d3262dae5f851fff71a25ba92942d0d5081639a84efff09f78c'
MANIFEST = '9347769d9138870a98943a8de08c7f8c17afc842cb030b6cab41c5d63c4ac37b'
TARGETS, STEPS = 10_001_748, 8102
SHAPE = dict(vocab=p.VOCAB, dim=64, heads=4, layers=8, length=128)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def specification(kind, seed):
    if kind not in KINDS:
        raise ValueError(kind)
    if digest(p.DATA/'manifest.json') != MANIFEST:
        raise ValueError('Changed v1 manifest')
    manifest = json.loads((p.DATA/'manifest.json').read_text())
    for i in range(1, 5):
        for ext in ('bin', 'jsonl'):
            file = p.DATA / f'train_{i}.{ext}'
            if digest(file) != manifest['sha256'][file.name]:
                raise ValueError(f'Changed training data {file}')
    order = json.loads(SCHEDULE.read_text())
    if order['index_sha256'] != INDEX or sum(order['steps']) != STEPS:
        raise ValueError('Unexpected training schedule')
    paths = [Path(__file__), p.ROOT/'phase0_model.py', p.ROOT/'network.py',
             Path(loader.__file__), Path(p.__file__), Path(controls.__file__), SCHEDULE]
    return dict(kind=kind, seed=seed, shape=SHAPE, manifest=MANIFEST,
                steps=STEPS, targets=TARGETS, shuffle=INDEX, batch=24, lr=.003,
                sources={path.name: digest(path) for path in paths},
                torch=str(torch.__version__), numpy=np.__version__, threads=1)


def data():
    batches = [p.dataset(i, 'train', 24) for i in range(1, 5)]
    shuffled = [row for part in controls.schedule(batches) for row in part]
    if len(shuffled) != STEPS or sum(int((y != loader.IGNORE).sum()) for _, y, _ in shuffled) != TARGETS:
        raise ValueError('Wrong training budget')
    return shuffled


def initialize(spec):
    torch.manual_seed(spec['seed'])
    net = Phase0LM(spec['kind'], **spec['shape'])
    counts = np.zeros(p.VOCAB, dtype=np.int64)
    for i in range(1, 5):
        ids = np.fromfile(p.DATA / f'train_{i}.bin', dtype='<u2')
        counts += np.bincount(ids, minlength=p.VOCAB)
    if counts.sum() != TARGETS:
        raise ValueError('Invalid base rate counts')
    with torch.no_grad():
        net.bias.copy_(torch.from_numpy(np.log1p(counts)))
    return net


def save(path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def validate(net):
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ArithmeticError('Nonfinite checkpoint')
    if net.kind in STRICT and (not net.strict or any(p.min() < 0 for p in net.parameters())):
        raise ArithmeticError('Strict sign constraint failed')
    if net.kind == 'semi_nonnegative' and any(b.down.min() < 0 for b in net.layers):
        raise ArithmeticError('Negative semi-nonnegative MLP output weights')


def train(kind, seed):
    spec = specification(kind, seed)
    path = OUT / f'{kind}_{seed}.pt'
    net = initialize(spec)
    if path.is_file():
        load(kind, seed)
        print('Verified existing checkpoint', path)
        return
    opt = torch.optim.AdamW(net.parameters(), lr=spec['lr'], betas=(.9, .95),
                            weight_decay=.01, foreach=True)
    rows = data()
    progress = path.with_suffix('.resume.pt')
    first, seen, elapsed, history = 0, 0, 0., []
    if progress.is_file():
        saved = torch.load(progress, weights_only=True, map_location='cpu')
        if saved['spec'] != spec:
            raise ValueError('Cannot resume after changing inputs')
        net.load_state_dict(saved['weights'])
        opt.load_state_dict(saved['optimizer'])
        history = saved['history']
        first, seen, elapsed = (history[-1][k] for k in ('step', 'targets', 'seconds'))
        if seen != sum(int((y != loader.IGNORE).sum()) for _, y, _ in rows[:first]):
            raise ValueError('Resume target count mismatch')
    start = time.monotonic()
    for step, (x, y, _) in enumerate(rows[first:], first+1):
        lr = spec['lr'] * min(1., step/200) * (.55 + .45*math.cos(math.pi*step/STEPS))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        valid = y != loader.IGNORE
        states, _ = net.encode(x)
        scores = net.logits(states[-1][valid])
        gold = y[valid]
        loss = F.cross_entropy(scores, gold)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        seen += gold.numel()
        if step in (1, 25, STEPS) or step % 250 == 0:
            seconds = elapsed + time.monotonic() - start
            row = dict(step=step, targets=seen, seconds=seconds, lr=lr,
                       train_batch_ce=loss.item(), grad=grad.item())
            history.append(row)
            p.write_json(path.with_suffix('.progress'), history)
            print(kind, step, seen, round(seen/seconds), 'tok/s', round(loss.item(), 4), flush=True)
            if step % 1000 == 0:
                validate(net)
                save(progress, dict(spec=spec, weights=net.state_dict(),
                                    optimizer=opt.state_dict(), history=history))
    validate(net)
    if seen != TARGETS or spec != specification(kind, seed):
        raise ValueError('Training budget or provenance changed')
    record = dict(spec=spec, parameters=sum(p.numel() for p in net.parameters()), history=history)
    save(path, dict(record=record, weights=net.state_dict()))
    p.write_json(path.with_suffix('.json'), dict(record, sha256=digest(path)))
    load(kind, seed)
    progress.unlink(missing_ok=True)


def load(kind, seed):
    path = OUT / f'{kind}_{seed}.pt'
    rec = json.loads(path.with_suffix('.json').read_text())
    if rec['spec'] != specification(kind, seed) or rec['sha256'] != digest(path):
        raise ValueError('Changed training provenance or checkpoint')
    state = torch.load(path, weights_only=True, map_location='cpu')
    if rec != dict(state['record'], sha256=rec['sha256']):
        raise ValueError('Checkpoint and training record disagree')
    last = rec['history'][-1]
    if last['step'] != STEPS or last['targets'] != TARGETS:
        raise ValueError('Incomplete training')
    net = Phase0LM(kind, **SHAPE)
    net.load_state_dict(state['weights'])
    validate(net)
    return net.eval(), rec


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=KINDS)
    parser.add_argument('--seed', type=int, default=101)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / f'{args.kind}_{args.seed}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.kind, args.seed)
