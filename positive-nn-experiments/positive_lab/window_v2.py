"""Is an older part of a story useful? Paired LM continuations, single seed.

Run only with --run. A synthetic --smoke does not load any checkpoints or
corpus. See runs/phase2/windows/README.md for the frozen comparison.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from curriculum.loader import BOS, EOS, IGNORE
from . import progression as p
from . import phase2_train as phase
from .tied_lm import TiedLM

ROOT = p.ROOT.parent
OUT = p.RUNS / 'phase2' / 'windows'
ARMS = ('C', 'signed', 'tied_B')
LIMITS = {'train': 250_000, 'val': 20_000}
LENGTHS = (128, 256)
SEED = 101
DRAW = 684329
BATCH = 16


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass
class Doc:
    key: str
    family: str
    tokens: np.ndarray  # Recorded target sequence including EOS.


def select(split):
    """Hash order is independent of source difficulty and checkpoint scores."""
    require(split in LIMITS, 'Only train and val are allowed')
    candidates, digests = [], {}
    for stage in range(1, 5):
        base = phase.V2 / f'{split}_{stage}'
        text, binary = base.with_suffix('.jsonl'), base.with_suffix('.bin')
        for path in (text, binary):
            digests[path.name] = phase.sha(path)
        buf = np.memmap(binary, dtype='<u2', mode='r')
        with text.open() as stream:
            for row in map(json.loads, stream):
                if row['source'] != 'stories':
                    continue
                require((row['split'], row['stage'], row['mode']) == (split, stage, 'lm'),
                        'Mixed record metadata')
                start, n = row['offset'], row['tokens']
                ids = buf[start:start+n]
                require(len(ids) == n and n <= 512 and ids[-1] == EOS, 'Bad story bounds')
                rank = hashlib.sha256(f"{DRAW}/{row['id']}".encode()).digest()
                candidates.append((rank, Doc(row['id'], row['family'], ids)))
    docs, count = [], 0
    for _, doc in sorted(candidates, key=lambda x: x[0]):
        ids = doc.tokens.astype(np.int64)
        require(ids[:-1].min() >= 4 and ids.max() < p.VOCAB, 'Invalid token')
        docs.append(Doc(doc.key, doc.family, ids))
        count += len(ids)
        if count >= LIMITS[split]:
            break
    require(LIMITS[split] <= count < LIMITS[split]+512, 'Incomplete story cohort')
    return docs, digests


def schedule(docs):
    """One common set of target intervals. Only the left context can change."""
    rows = []
    for i, doc in enumerate(docs):
        n = len(doc.tokens)
        lo = 0
        while lo < n:
            hi = min(n, 128 if lo == 0 else lo + 64)
            rows.append((i, lo, hi))
            lo = hi
    rng = random.Random(DRAW)
    rng.shuffle(rows)
    rows.sort(key=lambda t: min(256, t[2])//16)
    groups = [rows[k:k+BATCH] for k in range(0, len(rows), BATCH)]
    rng.shuffle(groups)
    return groups


def batches(docs, groups, width):
    """Score each target once. Context-only tokens never contribute to threshold updates."""
    sources = [np.r_[BOS, d.tokens[:-1]] for d in docs]
    result = []
    for group in groups:
        k = max(min(end, width) for _, _, end in group)
        x = np.zeros((len(group), k), dtype=np.int64)
        y = np.full_like(x, IGNORE)
        late = np.zeros_like(x, dtype=bool)
        for b, (i, begin, end) in enumerate(group):
            left = max(0, end-width)
            x[b, :end-left] = sources[i][left:end]
            y[b, begin-left:end-left] = docs[i].tokens[begin:end]
            late[b, begin-left:end-left] = np.arange(begin, end) >= 128
        result.append(tuple(torch.from_numpy(t) for t in (x, y, late)))
    return result


def paired(docs):
    groups = schedule(docs)
    streams = {width: batches(docs, groups, width) for width in LENGTHS}
    h = hashlib.sha256()
    count = 0
    for (x, y, late), (xx, yy, ll) in zip(*streams.values(), strict=True):
        m, mm = y != IGNORE, yy != IGNORE
        require(torch.equal(y[m], yy[mm]) and torch.equal(x[m], xx[mm])
                and torch.equal(late[m], ll[mm]), 'Unmatched update')
        h.update(y[m].numpy().astype('<u2').tobytes())
        h.update(b'\xff\xff')
        count += int(m.sum())
    require(count == sum(len(d.tokens) for d in docs), 'Token count')
    meta = dict(ids=[d.key for d in docs], targets=count, steps=len(groups),
                target_order_sha256=h.hexdigest())
    return streams, meta


def anchors(docs):
    """Exact rolling intervals. Keep the last 128 inputs identical across all probes."""
    rng = random.Random(DRAW+1)
    points = []
    for i, doc in enumerate(docs):
        x = np.r_[BOS, doc.tokens[:-1]]
        for t in range(144+rng.randrange(8), len(doc.tokens)-1, 8):
            # Target t has t preceding text tokens. EOS is excluded from probes.
            long = x[max(0, t-255):t+1]
            short = long[-128:]
            old = len(long)-128
            needs_bos = long[0] == BOS
            for j in range(1, len(docs)):
                donor = docs[(i+j) % len(docs)]
                if donor.family != doc.family and len(donor.tokens)-1 >= old:
                    break
            else:
                raise ValueError('No adequate donor story')
            alternate = np.r_[BOS, donor.tokens[:old-1]] if needs_bos else donor.tokens[:old]
            swapped = np.concatenate((alternate, short))
            require(len(swapped) == len(long) and np.array_equal(swapped[-128:], short),
                    'Changed recent context')
            points.append((i, t, int(doc.tokens[t]), short, long, swapped))
    require(points, 'No late probe positions')
    return points


@torch.no_grad()
def extend(net):
    """Identical extension in BOTH training arms, with new trainable bias columns."""
    for block in net.layers:
        b = block.bias
        require(tuple(b.shape) == (2, 128), 'Expected two 128-position bias rows')
        block.bias = torch.nn.Parameter(torch.cat([b, b[:, -1:].expand(-1, 128)], dim=1))
        pos = torch.arange(256)
        distance = (pos[:, None] - pos[None, :]).abs()
        mask = torch.tril(torch.ones((256, 256)), diagonal=-1)
        mask[0, 0] = 1
        require(torch.equal(distance[:128, :128], block.distance) and
                torch.equal(mask[:128, :128], block.mask), 'Changed old positions')
        block.distance, block.mask = distance, mask
    return net


def train(net, stream):
    # A fresh optimizer in both branches avoids sharing or extrapolating Adam history.
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, betas=(.9, .95), weight_decay=.01)
    t0 = time.monotonic()
    loss_sum = count = positions = 0
    for x, y, _ in stream:
        valid = y != IGNORE
        opt.zero_grad(set_to_none=True)
        states, traces = net.encode(x)
        loss = F.cross_entropy(net.logits(states[-1][valid]), y[valid])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        net.step_threshold(traces, valid)
        nt = int(valid.sum())
        loss_sum += nt*loss.item()
        count += nt
        positions += x.numel()
    net.eval()
    return dict(online_ce=loss_sum/count, targets=count, updates=len(stream),
                padded_input_positions=positions, elapsed_seconds=time.monotonic()-t0)


@torch.inference_mode()
def rolling(net, stream):
    total, count = np.zeros(3), np.zeros(3, dtype=np.int64)
    for x, y, late in stream:
        valid = y != IGNORE
        logits = net.logits(net.encode(x)[0][-1][valid])
        ce = F.cross_entropy(logits, y[valid], reduction='none').double()
        for i, v in enumerate((ce, ce[~late[valid]], ce[late[valid]])):
            total[i] += v.sum().item()
            count[i] += len(v)
    require(min(count) > 0 and np.isfinite(total).all(), 'Validation loss')
    return {key: dict(targets=int(n), ce=float(s/n), ppl=math.exp(s/n))
            for key, s, n in zip(('all', 'first128', 'later'), total, count)}


@torch.inference_mode()
def exact(net, probes):
    losses = np.empty((len(probes), 3), dtype=np.float64)
    for col in range(3):
        for offset in range(0, len(probes), BATCH):
            rows = probes[offset:offset+BATCH]
            x = [torch.from_numpy(row[3+col]) for row in rows]
            labels = torch.tensor([p[2] for p in rows])
            end = torch.tensor([len(seq)-1 for seq in x])
            padded = torch.nn.utils.rnn.pad_sequence(x, batch_first=True)
            states = net.encode(padded)[0][-1]
            scores = net.logits(states[torch.arange(len(rows)), end])
            losses[offset:offset+len(rows), col] = F.cross_entropy(scores, labels, reduction='none').numpy()
    require(np.isfinite(losses).all(), 'Nonfinite probe losses')
    return losses


def contrast(index, delta):
    """Paired token-weighted estimate with a bootstrap over whole stories."""
    _, group = np.unique(index, return_inverse=True)
    sizes = np.bincount(group)
    sums = np.bincount(group, weights=delta)
    boot = np.random.default_rng(DRAW).integers(len(sizes), size=(2000, len(sizes)))
    means = sums[boot].sum(1) / sizes[boot].sum(1)
    return dict(gain_nats=float(delta.mean()), interval=np.quantile(means, [.025, .975]).tolist(),
                stories_improved=int((sums > 0).sum()), stories=len(sizes))


def evaluate(net, val, probes):
    net.eval()
    scores = {str(w): rolling(net, stream) for w, stream in val.items()}
    require(abs(scores['128']['first128']['ce'] - scores['256']['first128']['ce']) < 2e-5,
            'Mismatch before extra history is possible')
    losses = exact(net, probes)
    idx = [row[0] for row in probes]
    return dict(rolling=scores, exact_mean=losses.mean(0).tolist(),
                extra_context=contrast(idx, losses[:, 0]-losses[:, 1]),
                matched_donor=contrast(idx, losses[:, 2]-losses[:, 1]),
                exact_losses=losses.tolist())


def smoke():
    """Only deterministic synthetic sequences and tiny, untrained networks."""
    torch.manual_seed(27)
    docs = [Doc(str(i), str(i), np.r_[np.arange(n-1) % 83 + 4+i, EOS].astype(np.int64))
            for i, n in enumerate((60, 128, 129, 179, 256, 274, 420))]
    val, meta = paired(docs)
    points = anchors(docs)
    for i, t, y, short, long, donor in points:
        require(docs[i].tokens[t] == y and np.array_equal(short, docs[i].tokens[t-128:t])
                and len(long) == min(t+1, 256) and not np.array_equal(long, donor), 'Anchor slice')
    for kind in ARMS:
        cls = TiedLM if kind == 'tied_B' else p.ProgressiveLM
        net = cls(kind, 8, 1).eval()
        x = val[128][0][0][:2]
        before = net.encode(x)[0][-1].detach().clone()
        extend(net)
        require(torch.equal(net.encode(x)[0][-1], before), 'Changed short-window prediction')
        report = evaluate(net, val, points)
        require(report['rolling']['256']['all']['targets'] == meta['targets'], 'Wrong targets')
        stats = train(net, val[256][:1])
        require(stats['updates'] == 1, 'Synthetic training smoke')
    print('Passed all three synthetic arms, matched windows, exact suffix and donor checks.')


def run(arms):
    require(phase.sha(phase.V2/'tokenizer.json') == phase.sha(p.DATA/'tokenizer.json'), 'Tokenizer')
    train_docs, files = select('train')
    val_docs, val_files = select('val')
    for field in ('key', 'family'):
        identities = [getattr(doc, field) for doc in train_docs+val_docs]
        require(len(set(identities)) == len(identities), 'Repeated document or family')
    train_input, train_meta = paired(train_docs)
    val, val_meta = paired(val_docs)
    probes = anchors(val_docs)
    sources = {f.name: phase.sha(f) for f in (Path(__file__), p.ROOT/'progression.py',
               p.ROOT/'network.py', p.ROOT/'tied_lm.py', p.ROOT/'phase2_train.py',
               phase.V2/'tokenizer.json')}
    design = dict(data={**files, **val_files}, sources=sources, train=train_meta, val=val_meta,
                  probe_positions=[[i, t] for i, t, *_ in probes],
                  unchanged_donors=sum(np.array_equal(row[4], row[5]) for row in probes),
                  exact_loss_columns=['last_128', 'up_to_256', 'older_donor'],
                  torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads())
    ident = OUT/'inputs.json'
    if ident.is_file():
        require(json.loads(ident.read_text()) == design, 'Input drift')
    else:
        p.write_json(ident, design)
    print('Targets', train_meta['targets'], val_meta['targets'], 'probes', len(probes), flush=True)
    for arm in arms:
        origin = phase.origin(arm, SEED)
        require(origin.is_file() and origin.with_suffix('.json').is_file(), f'Missing {origin}')
        start_hash = phase.sha(origin)
        scores = {}
        for label in ('before', '128', '256'):
            path = OUT/f'{arm}_{label}.json'
            if path.exists():
                row = json.loads(path.read_text())
                require(row['origin'] == start_hash and row['inputs'] == phase.sha(ident),
                        'Cached comparison changed')
            else:
                net = extend(phase.load(origin))
                require(phase.sha(origin) == start_hash and
                        sum(x.numel() for x in net.parameters()) == 790529, 'Model identity')
                stats = None if label == 'before' else train(net, train_input[int(label)])
                row = dict(arm=arm, condition=label, origin=start_hash, inputs=phase.sha(ident),
                           fit=stats, **evaluate(net, val, probes))
                p.write_json(path, row)
            scores[label] = row
            print(arm, label, row['exact_mean'], row['extra_context'], flush=True)
        idx = [row[0] for row in probes]
        short, long = [np.asarray(scores[k]['exact_losses']) for k in ('128', '256')]
        summary = dict(arm=arm, seed=SEED, origin=start_hash, inputs=phase.sha(ident),
                       # Positive gains favor training at 256 or using more history.
                       deployed=contrast(idx, short[:, 0]-long[:, 1]),
                       training_at_fixed_128=contrast(idx, short[:, 0]-long[:, 0]),
                       training_at_fixed_256=contrast(idx, short[:, 1]-long[:, 1]),
                       within_long=contrast(idx, long[:, 0]-long[:, 1]),
                       versus_donor=contrast(idx, long[:, 2]-long[:, 1]))
        p.write_json(OUT/f'{arm}_summary.json', summary)
        print(arm, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--arms', nargs='+', default=ARMS, choices=ARMS)
    parser.add_argument('--threads', type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.smoke:
        smoke()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT/'.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.arms)
