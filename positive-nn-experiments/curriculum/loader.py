"""Record-aware next-token batches. Use the new tokenizer with new weights."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'corpus_v1' / 'data'
BOS, EOS, PAD, IGNORE = 2, 3, 0, -100


def windows(ids, mode, context):
    """Predict every token once, including EOS. Overlap long stories for context."""
    if context < 2:
        raise ValueError('Need room for context')
    if len(ids) == 0 or ids[-1] != EOS:
        raise ValueError('Missing end of record')
    if len(ids) > context and mode != 'lm':
        raise ValueError('A complete question and answer must fit one window')
    source = np.empty(len(ids), dtype=np.int64)
    source[0] = BOS
    source[1:] = ids[:-1]
    scored = 0
    while scored < len(ids):
        end = min(len(ids), context if scored == 0 else scored + context // 2)
        start = max(0, end-context)
        y = ids[start:end].astype(np.int64)
        y[:scored-start] = IGNORE
        yield source[start:end], y
        scored = end


def batches(stage, split='train', *, batch_size=32, context=128, data=DATA):
    """Yield int64 (x, y) arrays in build order. Right padding has ignored labels."""
    if stage not in (1, 2, 3, 4) or split not in ('train', 'val', 'test'):
        raise ValueError('Invalid split or stage')
    if batch_size < 1:
        raise ValueError('Invalid batch size')
    base = Path(data) / f'{split}_{stage}'
    ids = np.memmap(base.with_suffix('.bin'), mode='r', dtype='<u2')
    batch = []
    offset = 0
    with base.with_suffix('.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if (r['stage'], r['split'], r['offset']) != (stage, split, offset):
                raise ValueError('Incorrect record order or offset')
            end = offset + r['tokens']
            if end > len(ids):
                raise ValueError('Incomplete token file')
            for pair in windows(ids[offset:end], r['mode'], context):
                batch.append(pair)
                if len(batch) == batch_size:
                    yield _pad(batch)
                    batch = []
            offset = end
    if offset != len(ids):
        raise ValueError('Unindexed trailing tokens')
    if batch:
        yield _pad(batch)


def _pad(batch):
    size = (len(batch), max(len(x) for x, _ in batch))
    xs = np.full(size, PAD, dtype=np.int64)
    ys = np.full(size, IGNORE, dtype=np.int64)
    for i, (x, y) in enumerate(batch):
        xs[i, :len(x)] = x
        ys[i, :len(y)] = y
    return xs, ys


if __name__ == '__main__':
    manifest = json.loads((DATA / 'manifest.json').read_text())
    for split in ('train', 'val', 'test'):
        total = 0
        for stage in range(1, 5):
            stream = np.memmap(DATA / f'{split}_{stage}.bin', mode='r', dtype='<u2')
            n = 0
            for x, y in batches(stage, split):
                targets = y[y != IGNORE]
                if not np.array_equal(targets, stream[n:n+len(targets)]):
                    raise ValueError('Batch stream differs from source')
                n += len(targets)
            if n != len(stream) or n != manifest['parts'][f'{split}_{stage}']['tokens']:
                raise ValueError('Wrong number of supervised targets')
            total += n
        print(split, total, 'targets, in order, verified')
