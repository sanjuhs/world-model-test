"""Secondary fixed-suffix validation probes. Keep the original context study frozen."""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from curriculum.loader import BOS, DATA, EOS, IGNORE, _pad
from .context_check import (INPUT, SEED, Probe, contrast, evaluate, fingerprint,
                            save, validation)
from .progression import ProgressiveLM, RUNS, VOCAB

OUT = RUNS / 'long_context'
LENGTHS = (4, 8)


def suffix_probe(rows, length):
    """Cycle targets within groups without using labels for matching or sampling."""
    if length <= 0:
        raise ValueError('Suffix must be nonempty')
    pairs, groups = [], defaultdict(list)
    total = eligible = 0
    for source, stage, mode, x, y in rows:
        window = len(pairs)
        pairs.append((x, y))
        valid = np.flatnonzero(y != IGNORE)
        total += len(valid)
        # Require at least one earlier input token, retaining BOS if present.
        for p in valid[valid >= length]:
            eligible += 1
            suffix = x[p+1-length:p+1].astype('<u2').tobytes()
            groups[source, stage, mode, int(p), suffix].append(window)

    retained = defaultdict(list)
    rng = random.Random(SEED)
    suffixes, gold, last, stages, modes, perm = [], [], [], [], [], []
    matched_groups = same_prefix = 0
    for (_, stage, mode, pos, suffix), members in groups.items():
        if len(members) < 2:
            continue
        matched_groups += 1
        rng.shuffle(members)
        start = len(gold)
        for i, w in enumerate(members):
            nxt = (i+1) % len(members)
            other = members[nxt]
            same_prefix += int(np.array_equal(pairs[w][0][:pos+1], pairs[other][0][:pos+1]))
            retained[w].append((pos, len(gold)))
            suffixes.append(suffix)
            gold.append(int(pairs[w][1][pos]))
            last.append(int(pairs[w][0][pos]))
            modes.append(mode)
            stages.append(stage)
            perm.append(start+nxt)
    if not gold:
        raise ValueError('No matches')
    order = sorted(retained, key=lambda w: len(pairs[w][0]))
    batches = []
    for start in range(0, len(order), 24):
        subset = order[start:start+24]
        x, _ = _pad([pairs[w] for w in subset])
        coords = [(b*x.shape[1]+p, i) for b, w in enumerate(subset) for p, i in retained[w]]
        flat, indices = zip(*coords)
        batches.append((torch.from_numpy(x), torch.tensor(flat), np.array(indices)))
    gold, perm, last = map(np.array, (gold, perm, last))
    index = np.arange(len(gold))
    assert np.array_equal(np.sort(perm), index) and np.all(perm != index)
    assert all(suffixes[i] == suffixes[j] for i, j in enumerate(perm))
    meta = dict(length=length, seed=SEED, total=total, eligible=eligible, matched=len(gold),
                groups=matched_groups, identical_prefix=same_prefix,
                identical_label=int((gold == gold[perm]).sum()))
    return Probe(batches, last, gold, np.array(modes), np.array(stages), perm, meta), suffixes


def suffix_control(probe, suffixes, train, vocab=VOCAB):
    """Fit an add-one suffix-only predictor on stage 1. Bound counts to needed keys."""
    k = probe.metadata['length']
    ids = np.frombuffer(b''.join(suffixes), dtype='<u2')
    if np.any((ids == BOS) | (ids == EOS)):
        raise ValueError('Suffix crosses a record boundary')
    # Every record ends with EOS. A matching suffix cannot span two records.
    train = np.asarray(train, dtype='<u2')
    raw = train.tobytes()
    wanted = set(suffixes)
    totals, counts = Counter(), Counter()
    for i in range(k, len(train)):
        s = raw[2*(i-k):2*i]
        if s in wanted:
            totals[s] += 1
            counts[s, int(train[i])] += 1
    def losses(labels):
        return [math.log((totals[s]+vocab)/(counts[s, int(y)]+1))
                for s, y in zip(suffixes, labels)]
    real, permuted = losses(probe.gold), losses(probe.gold[probe.perm])
    if sorted(real) != sorted(permuted):
        raise AssertionError('Suffix-only NLL multiset changed')
    return contrast(real, permuted)


def score_file(path, probes, key):
    target = OUT / f'{path.stem}.json'
    digest = sha256(path.read_bytes()).hexdigest()
    if target.exists():
        cached = json.loads(target.read_text())
        if (cached['checkpoint_sha256'], cached['probe_sha256']) == (digest, key):
            return cached
    ck = torch.load(path, weights_only=True, map_location='cpu')
    net = ProgressiveLM(ck['kind'], ck['width'], ck['depth'])
    net.load_state_dict(ck['weights'])
    result = {name: ck[name] for name in ('kind', 'seed', 'stage', 'depth', 'width')}
    result.update(checkpoint_sha256=digest, probe_sha256=key)
    result['suffix'] = {k: evaluate(net, p) for k, p in probes.items()}
    save(target, result)
    return result


def report(meta, rows):
    lines = ["""# Does context still help when the last four or eight tokens are identical?

This secondary analysis follows the [one-token probe](../context_check/README.md).
Run from the repository root to evaluate all available growing64 checkpoints.
Unchanged checkpoints reuse cached scores.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m positive_lab.long_context

Every checkpoint sees the same four validation lessons. Within a source, lesson,
mode, window position and exact ordered suffix, shuffle the occurrences with seed
84137 and move each next-token label one place around the cycle. Exclude singleton
groups and require at least one input before the matched suffix. No occurrence maps
to itself. Keep identical labels and identical prefixes in every reported mean.
Coverage uses all scored validation targets as the denominator.

| Last tokens | Matched | Coverage | Groups | Same full prefix | Same label | Different label | Suffix-only gain |
|---:|---:|---:|---:|---:|---:|---:|---:|"""]
    for k, m in meta.items():
        n = m['matched']
        lines.append(f"| {k} | {n:,} | {n/m['total']:.1%} | {m['groups']:,} "
                     f"| {m['identical_prefix']/n:.1%} | {m['identical_label']/n:.1%} "
                     f"| {n-m['identical_label']:,} | {m['control']['gain']:.1f} |")
    lines.append("""
For each suffix length an add-one count model fitted to stage 1 training records
using only those tokens has exactly the same sorted loss values before and after
permutation. Gain is permuted minus actual mean negative log probability in nats
per matched token. Positive values favor the actual earlier prefix. The JSON
includes per-mode and per-lesson estimates and high-margin flips.

| Stage | Model | Seed | Last 4 gain | Last 8 gain | Last 4 prose | Last 8 prose | Last 4 QA | Last 8 QA |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|""")
    for row in rows:
        vals = []
        for mode in ('total', 'lm', 'qa'):
            for k in ('4', '8'):
                item = row['suffix'][k]
                result = item['total'] if mode == 'total' else item['by_mode'].get(mode)
                vals.append(f"{result['gain']:.5f}" if result else 'n/a')
        lines.append(f"| {row['stage']} | {row['kind']} | {row['seed']} | " + ' | '.join(vals) + ' |')
    lines.append("""
## Interpretation limits

The longer suffixes select different, increasingly repetitive subsets. Comparing
gain sizes across columns cannot isolate how much context is used at each distance.
Identical labels contribute exactly zero loss difference. An input nine tokens back
can drive the eight-token result. Template structure and repeated text can explain
it. A positive result alone cannot demonstrate reasoning or sustained retrieval.
QA scores include prompts and answers. The earlier checkpoints encounter validation
lessons beyond their training stage. This is one permutation with correlated tokens,
and the control verifies invariance only. No test split was used.
""")
    (OUT / 'README.md').write_text('\n'.join(lines))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    key = sha256(fingerprint().encode() + Path(__file__).read_bytes()).hexdigest()
    train = np.fromfile(DATA / 'train_1.bin', dtype='<u2')
    rows = list(validation())
    meta, probes = {}, {}
    for length in LENGTHS:
        p, suffixes = suffix_probe(rows, length)
        control = suffix_control(p, suffixes, train)
        assert control['gain'] == 0.
        probes[str(length)] = p
        meta[str(length)] = dict(**p.metadata, control=control)
        print(meta[str(length)], flush=True)
    paths = sorted(INPUT.glob('*_s[1-4].pt'), key=lambda p: (p.stem[-1], p.stem))
    results = []
    for path in paths:
        row = score_file(path, probes, key)
        results.append(row)
        print(path.stem, {k: result['total']['gain'] for k, result in row['suffix'].items()}, flush=True)
    save(OUT / 'summary.json', dict(probes=meta, checkpoints=results))
    report(meta, results)


if __name__ == '__main__':
    main()
