"""Probe earlier context with a fixed permutation of matched validation targets."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from curriculum.loader import BOS, EOS, IGNORE, DATA, _pad, windows
from .progression import ProgressiveLM, RUNS, VOCAB

SEED = 84137
OUT = RUNS / 'context_check'
INPUT = RUNS / 'growing64'


def validation():
    for stage in range(1, 5):
        stream = np.memmap(DATA / f'val_{stage}.bin', mode='r', dtype='<u2')
        offset = 0
        with (DATA / f'val_{stage}.jsonl').open() as rows:
            for row in map(json.loads, rows):
                if (row['stage'], row['lesson'], row['split'], row['offset']) != (stage, stage, 'val', offset):
                    raise ValueError('Unexpected validation row')
                end = offset + row['tokens']
                for x, y in windows(stream[offset:end], row['mode'], 128):
                    yield row['source'], stage, row['mode'], x, y
                offset = end
        if offset != len(stream):
            raise ValueError('Incomplete validation index')


@dataclass
class Probe:
    batches: list
    last: np.ndarray
    gold: np.ndarray
    mode: np.ndarray
    stage: np.ndarray
    perm: np.ndarray
    metadata: dict


def make_probe(rows):
    """Match without looking at next-token identity, then cycle each shuffled group."""
    groups = defaultdict(list)
    pairs = []
    total = after_first = 0
    for source, stage, mode, x, y in rows:
        window = len(pairs)
        pairs.append((x, y))
        valid = np.flatnonzero(y != IGNORE)
        total += len(valid)
        for pos in valid[valid > 0]:
            after_first += 1
            groups[source, stage, mode, int(pos), int(x[pos])].append(window)
    rng = random.Random(SEED)
    retained = defaultdict(list)
    gold, last, modes, stages, perm = [], [], [], [], []
    matched_groups = same_prefix = 0
    for (_, stage, mode, pos, token), members in groups.items():
        if len(members) == 1:
            continue
        matched_groups += 1
        rng.shuffle(members)
        start = len(gold)
        for k, window in enumerate(members):
            other = members[(k + 1) % len(members)]
            same_prefix += int(np.array_equal(pairs[window][0][:pos+1], pairs[other][0][:pos+1]))
            retained[window].append((pos, len(gold)))
            gold.append(int(pairs[window][1][pos]))
            last.append(token)
            modes.append(mode)
            stages.append(stage)
            perm.append(start + (k + 1) % len(members))
    if not gold:
        raise ValueError('No matched validation targets')
    perm, gold, last = map(np.array, (perm, gold, last))
    index = np.arange(len(gold))
    assert np.array_equal(np.sort(perm), index) and np.all(perm != index)
    assert np.array_equal(last[perm], last)
    order = sorted(retained, key=lambda w: len(pairs[w][0]))
    batches = []
    for start in range(0, len(order), 24):
        subset = order[start:start+24]
        x, _ = _pad([pairs[w] for w in subset])
        flat, target = zip(*[(b * x.shape[1] + p, i)
                             for b, w in enumerate(subset) for p, i in retained[w]])
        batches.append((torch.from_numpy(x), torch.tensor(flat), np.array(target)))
    metadata = dict(seed=SEED, total=total, after_first=after_first, matched=len(gold),
                    groups=matched_groups, identical_prefix=same_prefix,
                    identical_label=int((gold == gold[perm]).sum()))
    return Probe(batches, last, gold, np.array(modes), np.array(stages), perm, metadata)


def bigram_control(probe, train, vocab=VOCAB):
    """Laplace-smoothed previous-token model. Each record starts with BOS."""
    counts = np.zeros((vocab, vocab), dtype=np.int32)
    previous = np.r_[BOS, np.where(train[:-1] == EOS, BOS, train[:-1])]
    np.add.at(counts, (previous, train), 1)
    norm = counts.sum(axis=1)[probe.last] + float(vocab)
    def losses(y):
        return np.log(norm / (counts[probe.last, y] + 1.))
    a, b = losses(probe.gold), losses(probe.gold[probe.perm])
    if not np.array_equal(np.sort(a), np.sort(b)):
        raise AssertionError('Bigram NLL multiset changed')
    return contrast(a, b)


def contrast(a, b):
    n = len(a)
    actual, shuffled = math.fsum(a) / n, math.fsum(b) / n
    return dict(n=n, actual=actual, permuted=shuffled, gain=shuffled-actual)


def metrics(probe, actual, shuffled, prediction, margin):
    # At prefix i we scored label perm[i], so inverse[j] received label j.
    # For a fixed high-confidence target j, inspect its assigned prefix.
    inverse = np.argsort(probe.perm)
    high = (prediction == probe.gold) & (margin >= 1.)
    flipped = high & (prediction[inverse] != probe.gold)
    def subset(mask):
        n = int(high[mask].sum())
        lost = int(flipped[mask].sum())
        return dict(**contrast(actual[mask], shuffled[mask]), high=n, lost=lost,
                    lost_fraction=lost / n if n else None)
    return dict(total=subset(np.ones(len(actual), dtype=bool)),
                by_mode={str(m): subset(probe.mode == m) for m in np.unique(probe.mode)},
                by_lesson={str(s): subset(probe.stage == s) for s in np.unique(probe.stage)})


@torch.inference_mode()
def evaluate(net, probe):
    net.eval()
    n = len(probe.gold)
    actual, shuffled, margin = np.full((3, n), np.nan)
    prediction = np.full(n, -1)
    for x, flat, idx in probe.batches:
        states = net.encode(x)[0][-1].flatten(0, 1).index_select(0, flat)
        scores = net.logits(states)
        values, ids = scores.topk(2, dim=-1)
        prediction[idx] = ids[:, 0].numpy()
        margin[idx] = (values[:, 0] - values[:, 1]).numpy()
        y = np.stack((probe.gold[idx], probe.gold[probe.perm[idx]]), axis=1)
        nll = -scores.log_softmax(-1).gather(1, torch.from_numpy(y))
        actual[idx], shuffled[idx] = nll.numpy().T
    if not np.isfinite([actual, shuffled, margin]).all():
        raise ArithmeticError('Unscored or invalid target')
    return metrics(probe, actual, shuffled, prediction, margin)


def fingerprint():
    here = Path(__file__).resolve()
    paths = [here, here.with_name('network.py'), here.with_name('progression.py'),
             here.parents[1] / 'curriculum' / 'loader.py']
    paths.extend(DATA / f'val_{stage}.{ext}' for stage in range(1, 5) for ext in ('bin', 'jsonl'))
    return sha256(b''.join(sha256(path.read_bytes()).digest() for path in paths)).hexdigest()


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def score_file(path, probe, key):
    digest = sha256(path.read_bytes()).hexdigest()
    target = OUT / (path.stem + '.json')
    if target.exists():
        cached = json.loads(target.read_text())
        if (cached['checkpoint_sha256'], cached['probe_sha256']) == (digest, key):
            return cached
    ck = torch.load(path, weights_only=True, map_location='cpu')
    net = ProgressiveLM(ck['kind'], ck['width'], ck['depth'])
    net.load_state_dict(ck['weights'])
    row = {name: ck[name] for name in ('kind', 'seed', 'stage', 'depth', 'width')}
    row.update(checkpoint_sha256=digest, probe_sha256=key, **evaluate(net, probe))
    save(target, row)
    return row


def report(meta, baseline, rows):
    header = f"""# Do the growing models use earlier context?

Run from the repository root with one CPU thread. Repeating this command adds new
growing64 checkpoints and reuses results whose model and probe hashes match.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m positive_lab.context_check

All checkpoints see the same validation data from all four lessons, including future
lessons for earlier models. We retained {meta['matched']:,} of {meta['total']:,} scored targets
({meta['matched']/meta['total']:.1%}) in {meta['groups']:,} matched groups. We excluded window position
zero, padding, unscored overlap and singleton groups. Within each source, lesson,
mode, position and last input token, we shuffled occurrences with seed {SEED} and
moved each label one place around the cycle. No occurrence maps to itself.
{meta['identical_label']/meta['matched']:.1%} of replacement labels happened to agree and
{meta['identical_prefix']/meta['matched']:.1%} of matched prefixes were identical. Both remain in the averages.

Gain is permuted minus actual mean negative log probability in nats per matched token.
Positive values indicate that the actual earlier prefix helps predict the label.
The add-one bigram control fitted on stage 1 training tokens scored {baseline['actual']:.6f}
in both conditions, with exactly {baseline['gain']:.1f} gain and equal sorted per-token loss arrays.

High counts correct top predictions at least one nat above the runner-up.
Lost counts how often the assigned prefix changes such a prediction away from the
original label. We use the inverse permutation to follow each label to its new prefix.

| Stage | Depth | Model | Seed | Actual | Permuted | Gain | Prose gain | QA gain | High | Lost | Lost / high |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"""
    lines = [header]
    for row in rows:
        t, modes = row['total'], row['by_mode']
        pct = f"{t['lost_fraction']:.1%}" if t['high'] else 'n/a'
        lines.append(f"| {row['stage']} | {row['depth']} | {row['kind']} | {row['seed']} "
                     f"| {t['actual']:.4f} | {t['permuted']:.4f} | {t['gain']:.4f} "
                     f"| {modes['lm']['gain']:.4f} | {modes['qa']['gain']:.4f} "
                     f"| {t['high']:,} | {t['lost']:,} | {pct} |")
    lines.append("""
Each token receives equal weight. Repeating phrases and common tokens are more
likely to match. QA includes prompts and answers. See the JSON files for separate
lesson and mode estimates, including writing. Short multi-token spelling patterns,
punctuation and templates can all explain context sensitivity. The probe cannot
establish reasoning, long-range retrieval, or a benefit from growing the model.
The lost fraction conditions on the original model's confident successes and can
change with calibration. This is one fixed permutation of validation data, with
correlated tokens and no independent test evaluation.
""")
    (OUT / 'README.md').write_text('\n'.join(lines))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    key = fingerprint()
    probe = make_probe(validation())
    baseline = bigram_control(probe, np.fromfile(DATA / 'train_1.bin', dtype='<u2'))
    assert baseline['gain'] == 0.
    print(probe.metadata, baseline, flush=True)
    paths = sorted(INPUT.glob('*_s[1-4].pt'), key=lambda p: (p.stem[-1], p.stem))
    rows = []
    for path in paths:
        row = score_file(path, probe, key)
        print(path.stem, row['total'], flush=True)
        rows.append(row)
    save(OUT / 'summary.json', dict(probe=probe.metadata, bigram=baseline, checkpoints=rows))
    report(probe.metadata, baseline, rows)


if __name__ == '__main__':
    main()
