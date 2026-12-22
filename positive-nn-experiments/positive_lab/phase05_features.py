"""A validation screen of MLP concentration, selectivity and causal specificity.

Use .venv/bin/python -B -m positive_lab.phase05_features [--follow].
Only the two signed-backbone architectures share the final additive MLP used here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch
import torch.nn.functional as F

from curriculum import loader
from . import noun_probe, phase0_train as train, progression as p, word_units

OUT = p.RUNS / 'phase05' / 'features'
KINDS = ('semi_nonnegative', 'true_transformer')
SEEDS = (101, 202, 303)
DRAW_SEED = 71405
PER_NOUN, MASK = 32, 4


def inputs():
    path = loader.DATA / 'manifest.json'
    if train.digest(path) != train.MANIFEST:
        raise ValueError('Wrong corpus')
    manifest = json.loads(path.read_text())
    names = ['tokenizer.json'] + [f'{s}_{i}.{ext}' for s in ('train', 'val')
                                 for i in range(1, 5) for ext in ('bin', 'jsonl')]
    for name in names:
        if train.digest(loader.DATA / name) != manifest['sha256'][name]:
            raise ValueError(f'Changed input {name}')
    files = [Path(m.__file__) for m in (loader, noun_probe, word_units, p, train)] + [
        Path(__file__), p.ROOT / 'phase0_model.py', noun_probe.PLAN]
    classes, words = noun_probe.lexicon()
    tok = noun_probe.Tokenizer.from_file(str(loader.DATA / 'tokenizer.json'))
    _, ids = noun_probe.make_prompts(words, tok)
    return dict(manifest=train.MANIFEST, sources={f.name: train.digest(f) for f in files},
                classes=classes, words=words, ids=ids.tolist(), draw_seed=DRAW_SEED,
                per_noun=PER_NOUN, mask=MASK, torch=str(torch.__version__), numpy=np.__version__,
                validation_tokens=manifest['totals']['val']['tokens'])


def selection_batches(ids):
    """Sample occurrence numbers in build order and keep only prefixes before the noun."""
    rng = np.random.default_rng(DRAW_SEED)
    stream = np.concatenate([np.fromfile(loader.DATA/f'train_{s}.bin', dtype='<u2') for s in range(1, 5)])
    offsets = np.sort(np.concatenate([rng.choice(np.flatnonzero(stream == code), PER_NOUN,
                                                 replace=False) for code in ids]))
    prefixes = []
    cursor = 0
    for stage in range(1, 5):
        for x, y in loader.batches(stage, 'train', batch_size=256, context=128):
            valid = y != loader.IGNORE
            end = cursor + int(valid.sum())
            kept = offsets[np.searchsorted(offsets, cursor):np.searchsorted(offsets, end)]
            if len(kept):
                rows, cols = np.nonzero(valid)
                for k in kept:
                    i, j = rows[k-cursor], cols[k-cursor]
                    if y[i, j] != stream[k]:
                        raise ValueError('Training token offset mismatch')
                    prefixes.append((torch.tensor(x[i, :j+1]), int(stream[k])))
            cursor = end
    if cursor != train.TARGETS or len(prefixes) != PER_NOUN * len(ids):
        raise ValueError('Missing selection data')
    prefixes.sort(key=lambda pair: len(pair[0]))
    for start in range(0, len(prefixes), 48):
        x, y = zip(*prefixes[start:start+48])
        yield (torch.nn.utils.rnn.pad_sequence(x, batch_first=True, padding_value=loader.PAD),
               torch.tensor([len(seq)-1 for seq in x]), torch.tensor(y))


def magnitudes(h, down):
    """L2 norm of each unit's vector added to the residual stream."""
    return h.abs() * down.norm(dim=1)


def participation(a):
    """Effective number of equally large contributions. All zeros count as zero."""
    return a.sum(-1).square() / a.square().sum(-1).clamp_min(1.e-30)


def noun_means(values, gold, ids):
    labels = [gold == code for code in ids]
    if not all(mask.any() for mask in labels):
        raise ValueError('Missing noun')
    return torch.stack([values[mask].double().mean(0) for mask in labels])


def split(ids, fold):
    """Hold out alternating noun columns in every category."""
    matrix = np.array(ids).reshape(8, 8)
    return matrix[:, 1-fold::2].ravel().tolist(), matrix[:, fold::2].ravel().tolist()


def class_delta(per_noun, index):
    target = per_noun[index*4:(index+1)*4].mean(0)
    other = (per_noun.sum(0) - target*4) / (len(per_noun)-4)
    return target, other


def masks(activation, gold, ids, index):
    """Only the selection fold of training nouns enters either mask."""
    means = noun_means(activation, gold, ids)
    energy = noun_means(activation.square(), gold, ids).mean(0)
    t, o = class_delta(means, index)
    sd = (energy-means.mean(0).square()).clamp_min(0.).sqrt()
    rank = torch.where(sd > 1.e-8, (t-o)/sd, 0.)
    selected = torch.argsort(rank, descending=True, stable=True)[:MASK].tolist()
    control, imbalance = word_units.match(selected, energy.tolist())
    return dict(selected=selected, control=control, imbalance=imbalance,
                train_contrast=rank[selected].tolist(), train_energy=energy[selected].tolist(),
                control_energy=energy[control].tolist())


def collect(net, batches, ids):
    """Score all validation positions for concentration, retaining just the noun rows."""
    tensors = []
    lookup = torch.zeros(net.vocab, dtype=torch.bool)
    lookup[ids] = True
    sums = torch.zeros(len(net.layers), 4, dtype=torch.float64)
    for x, y, _ in batches:
        states, traces = net.encode(x)
        valid = y != loader.IGNORE
        for layer, trace, row in zip(net.layers, traces, sums, strict=True):
            h = trace[0][valid]
            a = magnitudes(h, layer.down)
            row[0] += len(h)
            row[1] += participation(a).double().sum()
            row[2] += (h == 0).sum()/h.size(1)
            row[3] += (h > 0).sum()/h.size(1)
        keep = valid & lookup[y.clamp_min(0)]
        if keep.any():
            h, _, _, _, u, _ = traces[-1]
            tensors.append((h[keep], u[keep], states[-1][keep], y[keep]))
    metrics = [dict(layer=i+1, tokens=int(n), effective=eff/n, zero_fraction=z/n, positive_fraction=pos/n)
               for i, (n, eff, z, pos) in enumerate(sums.tolist())]
    return metrics, tuple(torch.cat(values) for values in zip(*tensors))


def losses(net, state, gold):
    return torch.cat([F.cross_entropy(net.logits(s), y, reduction='none')
                      for s, y in zip(state.split(256), gold.split(256), strict=True)])


def intervene(net, h, u, clean, gold, ids, index, units):
    """Remove only the chosen rows of the final MLP at the prediction position."""
    down = net.layers[-1].down
    masked = h.clone()
    masked[:, units] = 0.
    changed = u + masked @ down
    loss_change = losses(net, changed, gold) - clean
    size = (h[:, units] @ down[units]).norm(dim=1)
    activity = magnitudes(h[:, units], down[units])
    summary = {}
    for key, value in (('ce', loss_change), ('magnitude', size), ('activation', activity)):
        t, o = class_delta(noun_means(value, gold, ids), index)
        if key == 'activation':
            summary['selectivity'] = float(((t-o)/(t+o).clamp_min(1.e-20)).mean())
        else:
            summary[key] = dict(target=float(t), other=float(o), specificity=float(t-o))
    return summary


@torch.inference_mode()
def evaluate(net, meta, selection, validation):
    if net.kind not in KINDS:
        raise ValueError('Expected signed attention and additive final MLP')
    net.eval()
    learned, labels = [], []
    down = net.layers[-1].down
    for x, col, y in selection:
        trace = net.encode(x)[1][-1]
        learned.append(magnitudes(trace[0][torch.arange(len(x)), col], down))
        labels.append(y)
    learned, labels = torch.cat(learned), torch.cat(labels)
    ids = meta['ids']
    layers, (h, u, state, gold) = collect(net, validation, ids)
    if any(r['tokens'] != meta['validation_tokens'] for r in layers):
        raise ValueError('Incomplete validation')
    torch.testing.assert_close(u + h @ down, state, rtol=1.e-5, atol=1.e-5)
    clean = losses(net, state, gold)
    results = []
    for fold in (0, 1):
        fit, held = split(ids, fold)
        keep = torch.isin(gold, torch.tensor(held))
        for i, name in enumerate(meta['classes']):
            row = masks(learned, labels, fit, i)
            row.update(fold=fold, category=name)
            for key in ('selected', 'control'):
                row[key + '_effect'] = intervene(net, h[keep], u[keep], clean[keep], gold[keep],
                                                held, i, row[key])
            a, b = row['selected_effect'], row['control_effect']
            row['adjusted'] = a['ce']['specificity'] - b['ce']['specificity']
            results.append(row)
    per_class = {c: mean(r['adjusted'] for r in results if r['category'] == c)
                 for c in meta['classes']}
    return dict(layers=layers, effective=mean(r['effective'] for r in layers),
                zero_fraction=mean(r['zero_fraction'] for r in layers),
                noun_counts=[int((gold == token).sum()) for token in ids],
                clean_noun_ce=float(noun_means(clean, gold, ids).mean()),
                masks=results, by_class=per_class, adjusted=mean(per_class.values()),
                imbalance=mean(r['imbalance'] for r in results),
                selectivity=mean(r['selected_effect']['selectivity'] for r in results),
                control_selectivity=mean(r['control_effect']['selectivity'] for r in results),
                target=mean(r['selected_effect']['ce']['target'] for r in results),
                other=mean(r['selected_effect']['ce']['other'] for r in results),
                control_specificity=mean(r['control_effect']['ce']['specificity'] for r in results))


def markdown(meta, records):
    n = sum(records[0]['noun_counts'])
    lines = ['# Which MLP units affect noun prediction?', '',
             f'Frozen width-64 language models. The screen covers {meta["validation_tokens"]:,} '
             f'v1 validation positions and {n:,} next-token occurrences of the '
             '[64 predefined nouns](../../../NOUN_PROBE.md). No training or test scoring occurred '
             'in this probe. These measurements do not change the scaling decision.', '']
    if len(records) < len(KINDS)*len(SEEDS):
        lines += [f'Partial cohort. {len(records)} of six checkpoints are complete.', '']
    else:
        for kind in KINDS:
            rows = [r for r in records if r['kind'] == kind]
            wins = [c for c in meta['classes'] if all(r['by_class'][c] > 0. for r in rows)]
            lines += [f"**{kind}** averaged {mean(r['effective'] for r in rows):.1f} effective "
                      f"units per layer and an adjusted effect of {mean(r['adjusted'] for r in rows):+.4f} "
                      f"nats per noun. {len(wins)}/8 categories had a positive adjusted effect in "
                      f"all three seeds" + (f" ({', '.join(wins)})." if wins else '.'), '']
    lines += ['## Contribution concentration', '',
              'For each token and layer, a unit contributes its activation times one output-weight '
              'row. For contribution lengths a, the effective count is (Σa)² / Σa², or zero when '
              'the update is silent. Equal contributions from k units give k. Each layer has 256 '
              'units. Lower counts indicate greater concentration. This measure includes negative '
              'GELU responses by magnitude. A positive-activation rate alone cannot compare '
              'ReLU and GELU sparsity.', '',
              '| Model | Seed | Effective count | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in records:
        values = ' | '.join(f"{layer['effective']:.1f}" for layer in row['layers'])
        lines.append(f"| {row['kind']} | {row['seed']} | {row['effective']:.1f} | {values} |")
    lines += ['', '### Semi-nonnegative ReLU activity', '',
              'Each entry is the fraction of all token and unit combinations with h > 0. '
              'The JSON also records exact-zero and positive fractions for both architectures.', '',
              '| Seed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |', '|---:|' + '---:|'*8]
    for row in records:
        if row['kind'] == 'semi_nonnegative':
            values = ' | '.join(f"{layer['positive_fraction']:.2%}" for layer in row['layers'])
            lines.append(f"| {row['seed']} | {values} |")
    lines += ['', '## Can four final-layer units influence a category selectively?', '',
              'For each category, use alternating columns of the noun table to select units. '
              'Sample 32 training prefixes per selection noun without replacement. Rank units by '
              'the target-minus-other difference in mean contribution length divided by its '
              'pooled standard deviation. Remove the top four. Separately remove four disjoint '
              'controls matched one-to-one on pooled mean squared contribution length. Match error '
              'is the sum of absolute differences divided by the average total of the two sets.', '',
              'Score every validation prefix for nouns in the other columns, then reverse the halves. '
              'Selection and measurement use different nouns, all familiar to the trained LM. '
              'Average occurrences within nouns, then nouns, categories and folds equally. '
              'Selectivity is the target-minus-other mean contribution length divided by their sum, '
              'averaged over units. A zero denominator contributes zero.', '',
              '| Model | Seed | Selectivity | Control | Match error | Target ΔCE | Other ΔCE | Control gap | Adjusted |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in records:
        cells = [f"{row[k]:+.4f}" for k in ('target', 'other', 'control_specificity', 'adjusted')]
        lines.append(f"| {row['kind']} | {row['seed']} | {row['selectivity']:+.3f} | "
                     f"{row['control_selectivity']:+.3f} | {row['imbalance']:.2%} | " +
                     ' | '.join(cells) + ' |')
    lines += ['', 'ΔCE is the increase in full-vocabulary loss in nats when units are zeroed at '
              'the position predicting the noun. Positive values indicate worse prediction. '
              'The gap subtracts the effect on the seven other categories from the target effect. '
              'Adjusted subtracts the matched-control gap from the selected-unit gap.', '',
              '### Adjusted effect by category', '',
              '| Model | Seed | ' + ' | '.join(meta['classes']) + ' |', '|---|---:|' + '---:|'*8]
    for row in records:
        values = ' | '.join(f"{row['by_class'][c]:+.4f}" for c in meta['classes'])
        lines.append(f"| {row['kind']} | {row['seed']} | {values} |")
    lines += ['', 'Masks may overlap across categories. Matching pooled unit energy leaves '
              'per-example differences in update length and direction. Repeated phrases, '
              'word frequency and prompt templates may drive effects. The two architectures '
              'differ in both activation and output-weight constraint. These comparisons cannot '
              'isolate either change or demonstrate general concept representations. '
              'Three seeds share the same examples.', '',
              '[Raw scores, masks and hashes](results.json) · [Implementation](../../../phase05_features.py)', '']
    return '\n'.join(lines)


def run(follow=False):
    meta = inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    models = [(kind, seed) for seed in SEEDS for kind in KINDS]
    selection, validation = None, None
    records = {}
    while len(records) < len(models):
        for kind, seed in models:
            path = train.OUT / f'{kind}_{seed}.pt'
            if (kind, seed) in records or not (path.is_file() and path.with_suffix('.json').is_file()):
                continue
            net, rec = train.load(kind, seed)
            checkpoint = OUT / f'{kind}_{seed}.json'
            key = dict(inputs=meta, checkpoint_sha256=rec['sha256'], kind=kind, seed=seed)
            saved = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
            if saved.get('key') == key:
                row = saved['result']
            else:
                if selection is None:
                    selection = list(selection_batches(meta['ids']))
                    validation = [b for i in range(1, 5) for b in p.dataset(i, 'val')]
                row = dict(kind=kind, seed=seed, checkpoint_sha256=rec['sha256'],
                           **evaluate(net, meta, selection, validation))
                p.write_json(checkpoint, dict(key=key, result=row))
            records[kind, seed] = row
            results = [records[m] for m in models if m in records]
            p.write_json(OUT / 'results.json', dict(inputs=meta, results=results))
            tmp = OUT / 'README.pending'
            tmp.write_text(markdown(meta, results))
            tmp.replace(OUT / 'README.md')
            print(kind, seed, row['effective'], row['selectivity'], row['adjusted'], flush=True)
        if not follow:
            break
        if len(records) < len(models):
            time.sleep(12)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(parser.parse_args().follow)
