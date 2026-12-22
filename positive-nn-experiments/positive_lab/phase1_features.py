"""Measure frozen Phase 1 checkpoints. Run from positive-nn-experiments.

.venv/bin/python -B -m positive_lab.phase1_features [--follow]
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from . import phase05_features as old, phase1_train as train
from . import phase1_features_core as core, phase1_features_data as data
from .progression import dataset, write_json

OUT = data.OUT
CELLS = [(k, seed) for k in train.KINDS for seed in train.SEEDS]


def historical():
    """Use the original scored v1 positions and sampling protocol, including subwords."""
    info = old.inputs()
    lookup = {token: i for i, token in enumerate(info['ids'])}
    fit, valid = [], []
    for x, col, y in old.selection_batches(info['ids']):
        for i, code in enumerate(y.tolist()):
            fit.append((x[i, :col[i]+1].clone(), lookup[code]))
    ids = torch.tensor(info['ids'])
    for stage in range(1, 5):
        for x, y, _ in dataset(stage, 'val'):
            for i, j in zip(*torch.where(torch.isin(y, ids))):
                valid.append((x[i, :j+1].clone(), lookup[int(y[i, j])]))
    valid.sort(key=lambda item: len(item[0]))
    return fit, valid, info


def inventory():
    train_rows, val_rows, info = data.dataset()
    old_train, old_val, legacy = historical()
    files = [Path(m.__file__) for m in (core, data, train, old)] + [Path(__file__), OUT / 'METHODS.md']
    inputs = dict(v2=info, v1=legacy, source_sha256={p.name: data.sha(p) for p in files},
                  train_manifest=train.MANIFEST, v1_validation_count=len(old_val))
    return inputs, (train_rows, val_rows), (old_train, old_val)


def key(inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def measure(net, rows, lex, depths):
    fitting, evaluation = rows
    tok = Tokenizer.from_file(str(data.V2 / 'tokenizer.json'))
    subsets, masks = core.choose(net, fitting, lex, tok, depths)
    # Verify both mixed interventions and real masks at diverse lengths. Verification
    # examples are chosen solely by position in the length-sorted input list.
    sample = [evaluation[i] for i in np.linspace(0, len(evaluation)-1, 12, dtype=int)]
    x, col, ids = next(core.batches(sample))
    variants = subsets[:, ids%2].flatten(2, 3)
    mix = torch.linspace(0., 1., variants.size(-1)).expand_as(variants[:, :, :1])
    err = max(core.verify(net, x, col, v, depths) for v in (mix, variants[:, :, :1]))
    values = core.measure(net, evaluation, lex, subsets, depths)
    layers = core.summarize(net, values, masks, depths)
    counts = torch.bincount(values[0], minlength=64)
    return dict(layers=layers, max_replay_logit_error=err, counts=counts.tolist())


def score(kind, seed, inputs, prose, legacy):
    net, rec = train.load(kind, seed)
    cache = OUT / f'{kind}_{seed}.json'
    info = dict(kind=kind, seed=seed, checkpoint_sha256=rec['sha256'], inputs_sha256=key(inputs))
    if cache.is_file():
        saved = json.loads(cache.read_text())
        if saved['identity'] == info:
            return
    start = time.monotonic()
    v2 = measure(net, prose, inputs['v2']['lexicon'], core.DEPTHS)
    if v2['counts'] != inputs['v2']['validation']['docs_by_word']:
        raise ValueError('Incomplete v2 lexical coverage')
    v1 = measure(net, legacy, inputs['v1'], (8,))
    layers = v2['layers']
    legacy_l8 = core.average(v1['layers'])
    legacy_l8['adjusted'] = legacy_l8['historical_ce']
    legacy_l8['target'] = legacy_l8['raw_ce']
    legacy_l8['other'] = mean(m['effects']['other']['raw']['ce'] for m in v1['layers'][0]['masks'])
    legacy_l8['control_specificity'] = mean(m['effects']['specificity']['control']['ce']
                                            for m in v1['layers'][0]['masks'])
    categories = {name: core.average([mask['metrics'] for layer in layers[:-1] for mask in layer['masks']
                                     if mask['category'] == name]) for name in inputs['v2']['lexicon']['classes']}
    summary = dict(**info, detail=cache.name, v1_l8=legacy_l8,
                   v2_l2_7=core.average(layers[:-1]), v2_l8=core.average(layers[-1:]), categories=categories,
                   max_replay_logit_error=max(v1['max_replay_logit_error'], v2['max_replay_logit_error']),
                   layers=[{k: v for k, v in row.items() if k != 'masks'} for row in layers])
    write_json(cache, dict(identity=info, summary=summary, v2=v2, v1=v1))
    print(kind, seed, 'seconds', round(time.monotonic()-start, 1),
          'L2–7', summary['v2_l2_7'], flush=True)


def table(records, group):
    lines = ['| Model | Seed | Raw CE | Adjusted CE | Raw mass | Adjusted mass | CE specificity | Mass specificity |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        s = r[group]
        lines.append(f"| [{r['kind']}]({r['detail']}) | {r['seed']} | {s['raw_ce']:+.5f} | "
                     f"{s['adjusted_ce']:+.5f} | {s['raw_mass_pp']:+.4f} | {s['adjusted_mass_pp']:+.4f} | "
                     f"{s['adjusted_ce_specificity']:+.5f} | {s['adjusted_mass_pp_specificity']:+.4f} |")
    return lines


def markdown(inputs, records):
    val, training = (inputs['v2'][k] for k in ('validation', 'train'))
    counts = val['docs_by_word']
    lines = ['# Which MLP features support word prediction in stories?', '',
             f"{len(records)} of nine wave-one checkpoints scored. The new assay covers "
             f"{val['positions']:,} word and document pairs in {val['matched_documents']} of "
             f"{val['documents']} validation prose documents. {sum(n >= 5 for n in counts)} of "
             "64 words occur in at least five validation documents. No validation coverage was used "
             "to select words.", '',
             'A positive CE change means removing the units increased exact next-token loss in nats. '
             'A positive mass change means removal reduced probability on the eight tokens in the '
             'word’s category, in percentage points. Raw measures full removal. Adjusted compares '
             'the selected units against controls after matching training perturbation energy. '
             'Specificity subtracts the effect on other categories from the adjusted effect on the '
             'target category.', '']
    if len(records) == len(CELLS):
        lines += ['## Mean results across three seeds, layers 2 through 7', '',
                  '| Model | Raw CE | Adjusted CE | Positive seeds | Raw mass | Adjusted mass | Positive seeds |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for kind in train.KINDS:
            rows = [r['v2_l2_7'] for r in records if r['kind'] == kind]
            m = core.average(rows)
            lines.append(f"| {kind} | {m['raw_ce']:+.5f} | {m['adjusted_ce']:+.5f} | "
                         f"{sum(r['adjusted_ce'] > 0 for r in rows)}/3 | {m['raw_mass_pp']:+.4f} | "
                         f"{m['adjusted_mass_pp']:+.4f} | {sum(r['adjusted_mass_pp'] > 0 for r in rows)}/3 |")
        lines += ['', 'Positive seed counts use the adjusted outcomes. Each seed sees the same evaluation '
                  'documents. These are descriptive results on validation data.', '']
    lines += ['## Individual checkpoints, layers 2 through 7', '', *table(records, 'v2_l2_7'),
              '', '## Final layer on the same v2 prose', '', *table(records, 'v2_l8'), '',
              '## Layer detail', '', 'Averages over available seeds. Effective count measures how many '
              'equally large units would have the observed contribution concentration. The lens columns '
              'count how many of the eight category tokens appear among the top 20 static vocabulary '
              'projections. These rankings omit context and downstream computation.', '',
              '| Model | Layer | Effective count | Selectivity | Raw CE | Adjusted CE | Raw mass | Adjusted mass | Lens | Control lens |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for kind in train.KINDS:
        for i, d in enumerate(core.DEPTHS):
            rows = [r['layers'][i] for r in records if r['kind'] == kind]
            if not rows:
                continue
            m = core.average(rows)
            lines.append(f"| {kind} | {d} | {m['effective']:.1f} | {m['selectivity']:+.3f} | "
                         f"{m['raw_ce']:+.5f} | {m['adjusted_ce']:+.5f} | {m['raw_mass_pp']:+.4f} | "
                         f"{m['adjusted_mass_pp']:+.4f} | {m['lens_top20']:.2f} | {m['control_lens_top20']:.2f} |")
    lines += ['', '## Categories in layers 2 through 7', '',
              'Mean effects over available seeds and both folds. A positive count uses the adjusted '
              'category mass effect in each seed. Shared words, documents and masks make these '
              'comparisons dependent.', '',
              '| Model | Category | Raw CE | Adjusted CE | Raw mass | Adjusted mass | Positive seeds |',
              '|---|---|---:|---:|---:|---:|---:|']
    for name in inputs['v2']['lexicon']['classes']:
        for kind in train.KINDS:
            group = [r['categories'][name] for r in records if r['kind'] == kind]
            if group:
                m = core.average(group)
                lines.append(f"| {kind} | {name} | {m['raw_ce']:+.5f} | {m['adjusted_ce']:+.5f} | "
                             f"{m['raw_mass_pp']:+.4f} | {m['adjusted_mass_pp']:+.4f} | "
                             f"{sum(r['adjusted_mass_pp'] > 0 for r in group)}/{len(group)} |")
    lines += ['', '## Control checks', '',
              'Scale is the retained fraction of the larger intervention after matching on training '
              'prefixes. The training energy difference is zero after matching. Validation energy '
              'differences can remain. Imbalance divides the absolute '
              'energy difference by the average of the two energies. The last column reports the '
              'maximum absolute logit difference in a replay check against full recomputation.', '',
              '| Model | Seed | L2–7 mean scale | Train before | Validation before | Validation after | Maximum replay error |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        s = r['v2_l2_7']
        lines.append(f"| {r['kind']} | {r['seed']} | {s['scale']:.3f} | {s['train_energy_imbalance']:.1%} | "
                     f"{s['held_raw_imbalance']:.1%} | {s['held_energy_imbalance']:.1%} | "
                     f"{r['max_replay_logit_error']:.2g} |")
    lines += ['', '## Historical v1 final-layer control', '',
              f"The original {inputs['v1_validation_count']:,} noun positions include exercises and "
              'partial words. These models were trained on v2. The historical gap keeps the old '
              'unscaled selected-minus-control specificity metric for comparison.', '',
              '| Model | Seed | Raw CE | Historical CE gap | Raw mass | Historical mass gap |',
              '|---|---:|---:|---:|---:|---:|']
    for r in records:
        s = r['v1_l8']
        lines.append(f"| {r['kind']} | {r['seed']} | {s['raw_ce']:+.5f} | {s['adjusted']:+.5f} | "
                     f"{s['raw_mass_pp']:+.4f} | {s['historical_mass_pp']:+.4f} |")
    lines += ['', '## Document coverage', '',
              f"Selection drew {training['positions']:,} first mentions from {training['matched_documents']:,} "
              f"wave-one training documents. Below, each word is followed by the number of distinct "
              'validation documents in which it occurs.', '', '| Category | Words and document counts |', '|---|---|']
    for i, name in enumerate(inputs['v2']['lexicon']['classes']):
        words = ', '.join(f'{data.WORDS[k]} ({counts[k]})' for k in range(8*i, 8*i+8))
        lines.append(f'| {name} | {words} |')
    lines += ['', 'Words vary in frequency, part of speech and typical surrounding text. '
              'Ablation effects can reflect copying or familiar phrasing. Neither a static readout direction '
              'nor a category-level effect by itself proves a dedicated semantic unit.', '',
              '[Methods](METHODS.md) · [Frozen inventory](lexicon.json) · [Summary and hashes](results.json) · '
              '[Scoring](../../../phase1_features.py) · [Interventions](../../../phase1_features_core.py)', '']
    return '\n'.join(lines)


def report(inputs):
    with (OUT / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = []
        for kind, seed in CELLS:
            path = OUT / f'{kind}_{seed}.json'
            if not path.is_file():
                continue
            row = json.loads(path.read_text())['summary']
            if (row['inputs_sha256'] == key(inputs) and
                    row['checkpoint_sha256'] == data.sha(train.path(kind, seed))):
                records.append(row)
        if records:
            write_json(OUT / 'results.json', dict(inputs=inputs, results=records))
            tmp = OUT / 'README.pending'
            tmp.write_text(markdown(inputs, records))
            tmp.replace(OUT / 'README.md')


def run(worker, workers, follow):
    if not 0 <= worker < workers:
        raise ValueError('Check worker index')
    inputs, prose, legacy = inventory()
    pending = CELLS[worker::workers]
    while pending:
        for kind, seed in pending.copy():
            src = train.path(kind, seed)
            if not (src.is_file() and src.with_suffix('.json').is_file()):
                continue
            score(kind, seed, inputs, prose, legacy)
            pending.remove((kind, seed))
            report(inputs)
        if not follow or not pending:
            break
        time.sleep(15)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--worker', type=int, default=0)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--follow', action='store_true')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(**vars(cli.parse_args()))
