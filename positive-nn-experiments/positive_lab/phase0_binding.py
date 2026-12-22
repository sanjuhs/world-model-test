"""Mixed-length owner retrieval for Phase 0, from scratch, validation only.

Use the VARIED.md training examples, shuffle, full vocabulary and scene rule.
The larger Phase 0 models get a common warmup/cosine schedule and one pass.
The primary score counts 3-owner 'brief' scenes solved in both clause orders.
These are separate supervised models, never language-model checkpoints.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from curriculum import varied_owners as data
from .progression import ROOT, RUNS, write_json
from .varied_run import digest, pack

OUT = RUNS / 'phase0_binding'
KINDS = ('nonneg_asym', 'nonneg_cp', 'true_transformer', 'semi_nonnegative')
SHAPE = dict(dim=64, layers=8, heads=4, length=128)
BATCH = 64
TRAIN_INPUTS = 2_097_576
PEAK_LR = .003
WARMUP = 100


def sources():
    files = (Path(__file__), ROOT/'phase0_model.py', ROOT/'varied_run.py',
             ROOT/'network.py', ROOT/'progression.py', Path(data.__file__),
             ROOT.parent/'curriculum'/'binding.py')
    return {p.name: digest(p) for p in files}


def row_hash(rows):
    # The length prefix makes this unambiguous. Each token ID fits in a byte.
    h = hashlib.sha256()
    for x, y in rows:
        h.update(bytes((len(x), *x, y)))
    return h.hexdigest()


def training(seed):
    rows = list(data.training(seed, mixed=True))
    if len(rows) != data.TRAIN_SIZE or sum(len(x) for x, _ in rows) != TRAIN_INPUTS:
        raise ValueError('Unexpected mixed-length training budget')
    random.Random(seed + 7701).shuffle(rows)
    return list(pack(rows, BATCH)), row_hash(rows)


def validation():
    batches = {}
    hashes = {}
    for n in (2, 3, 4):
        frames = data.heldout(n, mixed=True, split='val')
        if frames.keys() != data.FRAMES.keys() or any(
                len(rows) != data.EVAL_SCENES * 2 * n for rows in frames.values()):
            raise ValueError('Incomplete mixed-length validation set')
        batches[str(n)] = {f: list(pack(rows, 128)) for f, rows in frames.items()}
        hashes[str(n)] = {f: row_hash(rows) for f, rows in frames.items()}
    return batches, hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def predict(net, ids, lengths):
    states, _ = net.encode(ids)
    return net.logits(states[-1][torch.arange(len(ids)), lengths-1])


def fit(net, batches):
    opt = torch.optim.AdamW(net.parameters(), lr=PEAK_LR, weight_decay=.001)
    net.train()
    history = []
    start = time.monotonic()
    for step, (ids, lengths, y) in enumerate(batches, 1):
        progress = max(0, step-WARMUP) / max(1, len(batches)-WARMUP)
        lr = PEAK_LR * min(1., step/WARMUP) * (.625 + .375*math.cos(math.pi*progress))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(predict(net, ids, lengths), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        if step in (1, 25, len(batches)) or step % 200 == 0:
            history.append(dict(step=step, ce=loss.item(), lr=lr,
                                seconds=time.monotonic()-start))
            print(net.kind, history[-1], flush=True)
    return history


@torch.inference_mode()
def evaluate(net, batches, n):
    net.eval()
    hits = []
    for ids, lengths, y in batches:
        scores = predict(net, ids, lengths)
        if scores.shape != (len(ids), len(data.VOCAB)) or not torch.isfinite(scores).all():
            raise ValueError('Expected finite scores over the entire vocabulary')
        if net.kind.startswith('nonneg_') and scores.min() < 0:
            raise ValueError('Negative score in a nonnegative arm')
        hits.append(scores.argmax(-1) == y)
    # A scene can straddle two batches. Restore the complete order first.
    correct = torch.cat(hits).reshape(-1, 2*n)
    return dict(n_scenes=len(correct), scenes=int(correct.all(1).sum()),
                prompts=correct.numel(), correct=int(correct.sum()))


def specification(kind, seed):
    if kind not in KINDS:
        raise ValueError(kind)
    src = sources()
    return dict(kind=kind, seed=seed, split='val', regime='mixed',
                width=SHAPE['dim'], layers=SHAPE['layers'], heads=SHAPE['heads'],
                length=SHAPE['length'], vocab=len(data.VOCAB), batch=BATCH,
                training_examples=data.TRAIN_SIZE, training_inputs=TRAIN_INPUTS,
                steps=math.ceil(data.TRAIN_SIZE/BATCH), sources=src,
                model_sha256=src['phase0_model.py'])


def verified_record(kind, seed):
    """Reject incomplete runs, stale code, or changed checkpoints or scores."""
    spec = specification(kind, seed)
    pt = OUT / f'{kind}_{seed}.pt'
    rec = json.loads(pt.with_suffix('.json').read_text())
    if any(rec.get(k) != v for k, v in spec.items()) or rec.get('sha256') != digest(pt):
        raise ValueError('Stale or mismatched binding run')
    payload = torch.load(pt, map_location='cpu', weights_only=True)
    if rec != dict(payload['record'], sha256=rec['sha256']):
        raise ValueError('Binding record differs from saved checkpoint')
    primary = rec['scores']['3']['brief']
    if (primary['n_scenes'] != data.EVAL_SCENES or primary['prompts'] != 6*data.EVAL_SCENES
            or rec['primary'] != primary['scenes']/primary['n_scenes']
            or rec['history'][-1]['step'] != spec['steps']):
        raise ValueError('Unexpected binding score or training budget')
    return rec


def run(kinds, seed):
    pinned_sources = sources()
    from .phase0_model import Phase0LM

    OUT.mkdir(parents=True, exist_ok=True)
    val, val_sha = validation()
    batches, train_sha = training(seed)
    for kind in kinds:
        spec = specification(kind, seed)
        if spec['sources'] != pinned_sources:
            raise ValueError('Binding source changed since launch')
        pt = OUT / f'{kind}_{seed}.pt'
        with pt.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not pt.with_suffix('.json').exists():
                torch.manual_seed(seed)
                net = Phase0LM(kind, len(data.VOCAB), **SHAPE)
                history = fit(net, batches)
                if not all(torch.isfinite(p).all() for p in net.parameters()):
                    raise ValueError('Nonfinite binding weights')
                if kind.startswith('nonneg_') and any(p.min() < 0 for p in net.parameters()):
                    raise ValueError('Negative weights in a nonnegative arm')
                scores = {n: {f: evaluate(net, b, int(n)) for f, b in frames.items()}
                          for n, frames in val.items()}
                primary = scores['3']['brief']['scenes']/data.EVAL_SCENES
                rec = dict(spec, training_sha256=train_sha, validation_sha256=val_sha,
                           parameters=sum(p.numel() for p in net.parameters()),
                           history=history, scores=scores, primary=primary)
                if sources() != spec['sources']:
                    raise ValueError('Binding source changed during training')
                temp = pt.with_suffix('.tmp')
                torch.save(dict(weights=net.state_dict(), record=rec), temp)
                temp.replace(pt)
                write_json(pt.with_suffix('.json'), dict(rec, sha256=digest(pt)))
            rec = verified_record(kind, seed)
            if rec['training_sha256'] != train_sha or rec['validation_sha256'] != val_sha:
                raise ValueError('Binding data changed')
            print(kind, seed, 'three-owner brief', rec['scores']['3']['brief'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kinds', choices=KINDS, nargs='+', default=KINDS)
    p.add_argument('--seed', type=int, default=101)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
