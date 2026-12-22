"""Descriptive v1 pair outcomes stratified by v2 wave-one QA output support."""
from collections import Counter
import json
from pathlib import Path

import torch

from . import phase15_audit as audit, phase15_score as score
from .phase1_train import digest
from .progression import write_json

OUT = audit.OUT
LABELS = {'baseline':'Ordinary', 'answer':'Answer', 'contrast':'Contrast'}
COVERAGE = {'both':'Both seen', 'neither':'Neither seen'}


def pair_index():
    audit.train.specification('relu_signed', 101)
    with (audit.train.DATA/'train_1.jsonl').open() as stream:
        labels = {audit.split(r)[2] for r in map(json.loads,stream) if r['mode']=='qa'}
    rows, prepared, _ = audit.evidence.validation()
    index = {}
    for i, j in prepared.swap_pairs:
        if i >= j or prepared.prompt_lengths[i] != prepared.prompt_lengths[j]:
            continue
        a, b = rows[i], rows[j]
        seen = sum(audit.split(r)[2] in labels for r in (a,b))
        if (seen == 1 or a['question'] != b['question'] or a['answer'] == b['answer']
                or a['group'] != b['group'] or a['task'] != b['task']):
            raise ValueError('Changed v1 assignment structure or coverage')
        key = tuple(sorted((a['id'], b['id'])))
        index[key] = dict(task=a['task'], group=a['group'], coverage='both' if seen else 'neither')
    if Counter(r['coverage'] for r in index.values()) != {'both':33, 'neither':106}:
        raise ValueError('Unexpected output coverage')
    return index


def align(pairs, index):
    """Join by unordered ID pair. Exact and preference outcomes are symmetric."""
    out = {}
    for p in pairs:
        key = tuple(sorted(p['ids']))
        if (key in out or key not in index or index[key]['task'] != p['task']
                or index[key]['group'] != p['group']
                or p['choice'] not in ('correct','reversed','unchanged','tied')
                or type(p['exact']) is not bool):
            raise ValueError('Pair identity or outcome differs')
        out[key] = dict(exact=p['exact'], choice=p['choice'])
    if out.keys() != index.keys():
        raise ValueError('Missing v1 pairs')
    return out


def predictions(arm, index):
    data = json.loads(score.destination(arm).read_text())
    _, saved = score.checkpoint(arm)
    if (data['arm'] != arm or data['sha256'] != saved['sha256'] or data['spec'] != saved['spec']
            or data['audit_sources'] != score.provenance() or data['spec']['seed'] != 101):
        raise ValueError(f'Stale predictions for {arm}')
    out = align(data['v1_pairs'], index)
    if data['v1_swaps'] != dict(n=len(out), both_correct=sum(r['exact'] for r in out.values()),
                                both_preferred=sum(r['choice']=='correct' for r in out.values())):
        raise ValueError('Pair-level results disagree with totals')
    return out


def compare(keys, scores):
    """Count successes and paired changes against ordinary next-token training."""
    baseline = scores['baseline']
    out = {}
    for arm, values in scores.items():
        counts = Counter(values[k]['choice'] for k in keys)
        row = dict(n=len(keys), **{key:counts[key] for key in ('correct','reversed','unchanged','tied')})
        for metric, ok in [('generated', lambda p:p['exact']), ('preferred', lambda p:p['choice']=='correct')]:
            current = {k for k in keys if ok(values[k])}
            old = {k for k in keys if ok(baseline[k])}
            row[metric] = dict(hits=len(current), gained=len(current-old), lost=len(old-current))
        out[arm] = row
    return out


def run():
    index = pair_index()
    scores = {arm:predictions(arm,index) for arm in LABELS}
    by_coverage = {}
    for bucket in COVERAGE:
        keys = {k for k, r in index.items() if r['coverage']==bucket}
        by_coverage[bucket] = dict(tasks=dict(Counter(index[k]['task'] for k in keys)),
                                   groups=len({index[k]['group'] for k in keys}),
                                   records=len({i for k in keys for i in k}),
                                   outcomes=compare(keys,scores))
    by_task = {task:compare({k for k,r in index.items() if r['task']==task},scores)
               for task in sorted({r['task'] for r in index.values()})}
    files = [Path(__file__),Path(audit.__file__),Path(score.__file__),OUT/'results.json',
             *(score.destination(arm) for arm in LABELS)]
    return dict(inputs={p.name:digest(p) for p in files}, v1_manifest=audit.scoring.base.MANIFEST,
                v2_manifest=audit.train.MANIFEST, by_coverage=by_coverage, by_task=by_task,
                pairs=[dict(ids=list(k), **index[k], outcomes={arm:s[k] for arm,s in scores.items()})
                       for k in sorted(index)])


def report(result):
    lines = ['# Did the models transfer to v1 when answer strings were familiar?', '',
             'These are the same 139 v1 validation pairs for all three signed ReLU models at seed 101. '
             'Within each pair the question stays fixed, the passages have equal token lengths, '
             'and the correct answer changes. An answer is seen if its exact suffix string occurs '
             'as an answer in any v2 wave-one training QA record.', '',
             '| Training outputs | Model | Pairs | Both generated | Both preferred | Reversed | Unchanged | Tied |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    strata = result['by_coverage']
    for key, label in COVERAGE.items():
        for arm, r in strata[key]['outcomes'].items():
            lines.append(f"| {label} | {LABELS[arm]} | {r['n']} | {r['generated']['hits']} | "
                         f"{r['correct']} | {r['reversed']} | {r['unchanged']} | {r['tied']} |")
    lines += ['', 'Both generated requires the complete correct answer on each passage, including '
              'punctuation and the end marker. Both preferred compares the likelihoods of the two '
              'possible answers, requiring the right one to win on each passage. Reversed favors '
              'the incorrect answer twice. Unchanged favors the same answer for both passages. '
              'The last four columns partition the pairwise preference outcomes.', '',
              '## Matched changes from ordinary training', '',
              '| Training outputs | Intervention | Generated gained | Generated lost | Preferred gained | Preferred lost |',
              '|---|---|---:|---:|---:|---:|']
    for key, label in COVERAGE.items():
        for arm in ('answer','contrast'):
            r = strata[key]['outcomes'][arm]
            g, p = r['generated'], r['preferred']
            lines.append(f"| {label} | {LABELS[arm]} | {g['gained']} | {g['lost']} | {p['gained']} | {p['lost']} |")
    lines += ['', '## Why the two sets differ', '']
    for key, label in COVERAGE.items():
        d = strata[key]
        tasks = ', '.join(f"{task} ({n})" for task,n in sorted(d['tasks'].items()))
        lines.append(f"* **{label}** covers {d['groups']} groups and {d['records']} unique prompts across {tasks}.")
    lines += ['', 'The familiar labels occur exclusively in statement classification. Different tasks '
              'make up the unseen set. Several pairs reuse prompts from the same group. These results '
              'cannot isolate the effect of label familiarity or provide independent replication. '
              'An unseen QA answer may still appear in prose or use familiar subwords. '
              'This comparison is descriptive and leaves the original decision rule intact.', '',
              '[Matched outcomes by task and ID](transfer.json) · [Training audit](README.md) · '
              '[Analysis code](../../../phase15_transfer.py)', '',
              '    .venv/bin/python -B -m positive_lab.phase15_transfer', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = run()
    write_json(OUT/'transfer.json', data)
    (OUT/'TRANSFER.md').write_text(report(data))
    print(report(data))
