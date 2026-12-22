"""Post-training error analysis for the fixed Phase 1 v2 validation questions.

Every family answer is tested through EOS under each real prompt. A missing
match does not identify the generated text. Exclude the extra question-only
prefix from the prompt counts and never infer repetition from missing matches.
"""
import argparse
import fcntl
import json
from pathlib import Path
import time

import torch

from . import phase1_train as train, phase05_score as old, phase2_qa as qa
from .progression import write_json

OUT = train.ROOT / 'qa_errors'
CATEGORIES = ('correct', 'wrong_alternative', 'outside')
NAMES = dict(true_transformer='Transformer', semi_nonnegative='Semi', relu_signed='Signed ReLU')
CELLS = [(training, kind, seed) for training, kinds in (('v1', old.A), ('v2', train.KINDS))
         for kind in kinds for seed in train.SEEDS]


def category(i, prediction):
    return 'outside' if prediction is None else ('correct' if prediction == i else 'wrong_alternative')


def classify(families, jobs, predictions):
    """Return the exact candidate index per prompt, or None for no full match."""
    scores = qa.family_scores(families, predictions)
    groups, offset = [], 0
    for row in scores:
        n = len(row['ids'])
        if n not in (2, 4):
            raise ValueError('Unexpected family size')
        greedy = []
        tails = [tuple(suffix) for _, suffix in jobs[offset:offset+n]]
        if len(set(tails)) != n or any(not tail or tail[-1] != qa.EOS for tail in tails):
            raise ValueError('Expected distinct complete answer sequences')
        for i in range(n+1):
            start = offset+i*n
            variants = jobs[start:start+n]
            if (len(variants) != n or any(prefix != variants[0][0] for prefix, _ in variants)
                    or [tuple(suffix) for _, suffix in variants] != tails):
                raise ValueError('Mismatched alternative order')
            hits = [j for j, (_, hit) in enumerate(predictions[start:start+n]) if hit]
            if len(hits) > 1:
                raise ValueError('Greedy output matched multiple complete answers')
            if i < n:
                greedy.append(hits[0] if hits else None)
        if [x == i for i, x in enumerate(greedy)] != row['exact']:
            raise ValueError('Greedy diagonal mismatch')
        groups.append(dict(source=row['source'], task=row['task'], family=row['family'],
                           ids=row['ids'], answers=row['answers'], greedy=greedy, choice=row['choice']))
        offset += n*(n+1)
    if not offset == len(jobs) == len(predictions):
        raise ValueError('Incomplete prediction table')
    return groups, qa.summarize(scores)


def counts(groups):
    if not groups:
        raise ValueError('Empty analysis group')
    out = dict(n=0, groups=len(groups), correct=0, wrong_alternative=0, outside=0,
               same_answer_families=0, forced_families=0, exact_families=0, both_families=0,
               forced_hits=0, all_outside_families=0)
    for row in groups:
        greedy, choice = row['greedy'], row['choice']
        n = len(greedy)
        if not n or len(choice) != n:
            raise ValueError('Incomplete family')
        out['n'] += n
        for i, x in enumerate(greedy):
            out[category(i, x)] += 1
        forced_hits = sum(x == i for i, x in enumerate(choice))
        exact = all(x == i for i, x in enumerate(greedy))
        forced = forced_hits == n
        out['exact_families'] += int(exact)
        out['forced_families'] += int(forced)
        out['forced_hits'] += forced_hits
        out['both_families'] += int(exact and forced)
        out['same_answer_families'] += int(greedy[0] is not None and len(set(greedy)) == 1)
        out['all_outside_families'] += int(all(x is None for x in greedy))
    out['forced_family_rate'] = out['forced_families']/len(groups)
    out['exact_family_rate'] = out['exact_families']/len(groups)
    return out


def verify(count, summary):
    for k, m in [('n','n'),('groups','groups'),('correct','exact_hits'),
                 ('forced_hits','hits'),('forced_families','whole_hits'),
                 ('exact_families','whole_exact_hits')]:
        if count[k] != summary[m]:
            raise ValueError('Mismatch with archived QA scoring')
    if sum(count[k] for k in CATEGORIES) != count['n']:
        raise ValueError('Incomplete prompt error accounting')


def transition(previous, current):
    matrix = {a: {b: 0 for b in CATEGORIES} for a in CATEGORIES}
    for r, s in zip(previous, current, strict=True):
        if any(r[k] != s[k] for k in ('family','source','ids','answers')):
            raise ValueError('Order or alternatives changed')
        for i, (a, b) in enumerate(zip(r['greedy'], s['greedy'], strict=True)):
            matrix[category(i, a)][category(i, b)] += 1
    return matrix


def inputs():
    metadata, (families, jobs) = qa.inputs()
    if (len(families), sum(len(f['ids']) for f in families)) != (306, 636):
        raise ValueError('Expected the full v2 matched validation set')
    metadata['analysis'] = {p.name: train.digest(p) for p in
                            (Path(__file__), Path(train.__file__), Path(old.__file__))}
    return metadata, (families, jobs)


@torch.inference_mode()
def measure(cell, metadata, dataset, recompute=False):
    training, kind, seed = cell
    detail = f'{training}_{kind}_{seed}.json'
    path = OUT/detail
    model, rec = (train.base if training == 'v1' else train).load(kind, seed)
    reference, prior_hash = None, None
    if training == 'v1':
        ref = kind, seed, 'log1p_init', 0.
        saved = old.path(ref)
        reference = json.loads(saved.read_text())
        old.validate(reference, ref)
        prior_hash = train.digest(saved)
        if reference['sha256'] != rec['sha256']:
            raise ValueError('Wrong Phase 0.5 weights')
    spec = dict(training=training, kind=kind, seed=seed, sha256=rec['sha256'],
                detail=detail, prior_sha256=prior_hash)
    if path.exists() and not recompute:
        d = json.loads(path.read_text())
        if d['spec'] != spec or d['inputs'] != metadata:
            raise ValueError('Stale QA error cache. Use --recompute')
        groups, summary = d['groups'], d['summary']
    else:
        families, jobs = dataset
        groups, summary = classify(families, jobs, qa.predictions(model, jobs))
    if reference is not None and summary != reference['v2']['qa']:
        raise ValueError('Phase 0.5 summary failed to replay')
    row = dict(spec)
    for key in ('all', 'social', 'comprehension'):
        selected = groups if key == 'all' else [g for g in groups if g['source'] == key]
        row[key] = counts(selected)
        verify(row[key], summary[key])
    if row['all']['groups'] != 306 or row['all']['n'] != 636:
        raise ValueError('Incomplete validation set')
    if not path.exists() or recompute:
        write_json(path, dict(inputs=metadata, spec=spec, groups=groups, summary=summary))
    row['detail_sha256'] = train.digest(path)
    return row, groups


def assemble(data, metadata):
    rows = [data[c][0] for c in CELLS if c in data]
    paired = []
    for kind in old.A:
        for seed in train.SEEDS:
            left, right = ('v1', kind, seed), ('v2', kind, seed)
            if left not in data or right not in data:
                continue
            (a, earlier), (b, later) = data[left], data[right]
            delta = {k: b['all'][k] - v for k, v in a['all'].items()}
            paired.append(dict(kind=kind, seed=seed, delta=delta,
                               transitions=transition(earlier, later)))
    return dict(complete=set(data) == set(CELLS), rows=rows, paired=paired, inputs=metadata)


def markdown(result):
    lines = [
        '# Where do v2 answers go wrong?', '',
        'Each row scores the same **636 validation prompts in 306 families**. '
        'Each family holds the question fixed, changes the passage and has two or '
        'four distinct answers. Greedy success requires every token of the reference '
        'through punctuation and the end marker.', '',
        '| Training | Model | Seed | Correct | Other family answer | Outside | Same answer /306 | '
        'Choice families | Greedy families | Both methods |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in result['rows']:
        c = row['all']
        vals = [row['training'], NAMES[row['kind']], row['seed'], *(c[k] for k in CATEGORIES),
                c['same_answer_families'], f"{c['forced_families']} ({c['forced_family_rate']:.2%})",
                f"{c['exact_families']} ({c['exact_family_rate']:.2%})", c['both_families']]
        lines.append('| ' + ' | '.join(map(str, vals)) + ' |')
    lines += ['', 'The first three counts partition the prompts. “Other family answer” '
              'means the greedy answer was correct for a different passage in that family. '
              '“Outside” includes any mismatch with all candidate suffixes, even a different '
              'ending or a paraphrase. The text of those responses is unknown. '
              '“Same answer” counts only a single recognized answer repeated on every edit.', '',
              'Choice compares the total log probabilities of all family answers, including '
              'the end marker. The model never sees an answer list. Choice and greedy family '
              'counts require every variant to be correct, out of 306. “Both methods” counts '
              'the intersection of those successes.', '',
              '## Paired changes from v1 to v2 training', '',
              '| Model | Seed | Correct | Other family answer | Outside | Same answer | '
              'Choice families | Greedy families |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in result['paired']:
        vals = [NAMES[row['kind']], row['seed'], *(f"{row['delta'][k]:+d}" for k in
                (*CATEGORIES, 'same_answer_families', 'forced_families', 'exact_families'))]
        lines.append('| ' + ' | '.join(map(str, vals)) + ' |')
    lines += ['', 'Each difference is v2-trained minus v1-trained on the identical v2 prompts. '
              'The runs share seeds but differ in training corpus, update count and initial '
              'token biases. Signed ReLU has no v1 reference. These are descriptive checks.', '',
              'The [JSON](results.json) includes per-source counts, matched prompt transitions '
              '(rows v1 and columns v2) and links to per-family predictions. Each candidate '
              'index refers to the listed answer order. A null greedy index means no complete match.', '',
              'Run `.venv/bin/python -B -m positive_lab.phase1_qa_errors --recompute` '
              'from `positive-nn-experiments`. [Scoring code](../../../phase1_qa_errors.py)', '']
    if not result['complete']:
        lines.insert(2, '**Scoring in progress.**\n')
    return '\n'.join(lines)


def run(follow, recompute):
    metadata, dataset = inputs()
    data = {}
    while len(data) < len(CELLS):
        for cell in CELLS:
            if cell in data:
                continue
            training, kind, seed = cell
            if training == 'v2' and not train.path(kind, seed).with_suffix('.json').exists():
                continue
            data[cell] = measure(cell, metadata, dataset, recompute)
            print(*cell, data[cell][0]['all'], flush=True)
            result = assemble(data, metadata)
            write_json(OUT/'results.json', result)
            (OUT/'README.md').write_text(markdown(result))
        if not follow or len(data) == len(CELLS):
            break
        time.sleep(4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'analysis.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(**vars(args))
