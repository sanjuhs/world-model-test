"""Full v1 short-answer exam for primary final checkpoints. Use --dev for validation.

The default path calls final_exam.unlock before reading any test file. Only
mode=qa is scored. No answer options or task metadata are given to the models.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import tokenizers
import torch

from curriculum import build, loader
from . import examiner, final_exam, social_exam
from .progression import ROOT, RUNS

OUT = RUNS / 'qa_exam'
BATCH = 32
GROUP_SIZES = {'identify_item':2, 'find_container':2, 'preference_evidence':2,
               'belief_location':2, 'statement_kind':4}


def cohort(dev, manifest, digest):
    if dev:
        return social_exam.models(final_exam.PRIMARY, False)
    models = final_exam.unlock(manifest, digest, [])
    expected = {(k, s) for k in final_exam.KINDS for s in final_exam.SEEDS}
    if len(models) != 12 or {(meta['model'], meta['seed']) for _, meta in models} != expected:
        raise final_exam.Locked('The twelve primary checkpoints must all pass validation.')
    return models


def inputs(manifest, digest, split):
    paths = ['tokenizer.json']
    for stage in final_exam.STAGES:
        paths.extend([f'train_{stage}.jsonl', f'{split}_{stage}.jsonl', f'{split}_{stage}.bin'])
    hashes = {name: final_exam.sha(loader.DATA / name) for name in paths}
    if any(h != manifest['sha256'][name] for name, h in hashes.items()):
        raise ValueError('QA data or tokenizer hash differs from the corpus manifest')
    files = [Path(__file__), Path(final_exam.__file__), Path(examiner.__file__),
             Path(social_exam.__file__), Path(build.__file__), Path(loader.__file__),
             ROOT/'progression.py', ROOT/'network.py']
    return dict(split=split, batch=BATCH, manifest_sha256=digest, data_sha256=hashes,
                source_sha256={p.name:final_exam.sha(p) for p in files},
                torch=str(torch.__version__), tokenizers=tokenizers.__version__)


def records(split, manifest):
    for stage in final_exam.STAGES:
        name = f'{split}_{stage}'
        n = 0
        for r in examiner.read_lines(loader.DATA / f'{name}.jsonl'):
            if r['stage'] != stage or r['split'] != split:
                raise ValueError(f'Wrong split or stage in {name}')
            if r['mode'] == 'qa':
                n += 1
                yield r
        if n != manifest['parts'][name]['mode_counts']['qa']:
            raise ValueError(f'Missing QA rows in {name}')


def train_majority(training):
    """Per-task most frequent training answer. Resolve ties lexicographically."""
    counts = defaultdict(Counter)
    for r in training:
        if r['split'] != 'train':
            raise ValueError('Only training rows may fit the majority baseline')
        if r['mode'] == 'qa':
            counts[r['task']][r['answer']] += 1
    return {task:min(c, key=lambda answer: (-c[answer], answer))
            for task, c in sorted(counts.items())}


def prepare(rows):
    tok = tokenizers.Tokenizer.from_file(str(loader.DATA/'tokenizer.json'))
    cases = []
    for r in rows:
        prompt, suffix = build.render(r)
        if not prompt or not suffix or prompt + suffix != r['text']:
            raise ValueError('Incomplete or incorrectly rendered QA prompt')
        cases.append(dict(suite='qa', answer=r['answer'], prompt=prompt))
    # No metadata or candidates. The final logit at each correct prefix is
    # checked against the entire vocabulary, including punctuation and EOS.
    jobs = examiner.prepare(tok, cases)
    if len(jobs) != len(rows):
        raise ValueError('One unrestricted answer per QA record is required')
    payload = {}
    for i, _, prefix, target in jobs:
        r = rows[i]
        part = (r['split'], r['stage'])
        if part not in payload:
            payload[part] = (loader.DATA / f'{part[0]}_{part[1]}.bin').read_bytes()
        ids = prefix[1:] + target
        start = 2*r['offset']
        if (len(ids) != r['tokens'] or
                payload[part][start:start+2*len(ids)] != b''.join(x.to_bytes(2,'little') for x in ids)):
            raise ValueError(f'Token boundary mismatch for {r["id"]}')
    return cases, jobs


def predict(net, prepared):
    cases, jobs = prepared
    scored = examiner.score(social_exam.FinalExit(net), cases, jobs, batch_size=BATCH)
    if any(not math.isfinite(r['logp'][r['answer']][-1]) for r in scored):
        raise ArithmeticError('Nonfinite QA answer score')
    return [r['greedy_exact'][-1] for r in scored]


def summarize(rows, hits):
    if len(rows) != len(hits) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Each QA item must have exactly one result')
    buckets = defaultdict(list)
    groups = defaultdict(list)
    for r, success in zip(rows, hits):
        keys = [('all', 'all'), ('lesson', str(r['lesson'])), ('task', r['task'])]
        for k in keys:
            buckets[k].append(success)
        if r.get('group'):
            groups[r['group']].append((r, success))
    whole = defaultdict(list)
    for key, group in groups.items():
        first = group[0][0]
        expected = GROUP_SIZES.get(first['task'])
        if (len(group) != expected or len({r['answer'] for r, _ in group}) != expected
                or len({(r['task'], r['question'], r['lesson']) for r, _ in group}) != 1):
            raise ValueError(f'Incomplete or inconsistent QA group {key}')
        success = all(hit for _, hit in group)
        for k in [('all','all'), ('lesson',str(first['lesson'])), ('task',first['task'])]:
            whole[k].append(success)
    result = dict(lesson={}, task={})
    for (kind, key), values in sorted(buckets.items()):
        complete = whole[kind,key]
        stats = dict(n=len(values), hits=sum(values), exact=sum(values)/len(values),
                     groups=len(complete), group_hits=sum(complete),
                     group_exact=sum(complete)/len(complete) if complete else None)
        if kind == 'all':
            result['all'] = stats
        else:
            result[kind][key] = stats
    return result


def cached(folder, context, model, rows, compute):
    key = hashlib.sha256(json.dumps([context, model], sort_keys=True).encode()).hexdigest()
    dest = folder / f"{model['model']}_{model['seed']}_s4.json"
    if dest.is_file():
        saved = json.loads(dest.read_text())
        if saved['key'] == key:
            return saved['metrics'], True
    hits = compute()
    metrics = summarize(rows, hits)
    examiner.write(dest, dict(key=key, model=model, inputs=context, metrics=metrics,
                              correct={r['id']: hit for r, hit in zip(rows, hits)}))
    return metrics, False


def markdown(report):
    baseline = report['baseline']['metrics']
    rows = report['checkpoints']
    overall = baseline['all']
    split = 'validation' if report['split']=='val' else 'test'
    lines = [f'# All short answers · {split}', '',
             f"The exam covers {overall['n']:,} questions across four lessons. "
             f"A successful group requires a correct answer on every member. "
             f"There are {overall['groups']} matched groups.",
             '', 'Each model uses its final exit and the full vocabulary. A hit requires the entire '
             'greedy token sequence including punctuation and EOS. The scorer checks every argmax on '
             'the reference prefixes. This is equivalent to free greedy exact match because a single '
             'wrong token makes an exact answer impossible. No answer choices are supplied.',
             '', '**Oracle task majority** gets the task name from metadata and always predicts that '
             'task’s most frequent short answer across all four training stages including replay. '
             'Ties use lexicographic order. Models receive the passage and question only.',
             '', '## Results by checkpoint', '',
             '| Model | Seed | Exact | Whole groups | Lesson 1 | Lesson 2 | Lesson 3 | Lesson 4 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']

    def rate(stats, grouped=False):
        hits, n = ((stats['group_hits'], stats['groups']) if grouped else (stats['hits'], stats['n']))
        return f'{hits}/{n} ({hits/n:.1%})' if n else '—'

    def overall_line(name, seed, scores):
        cells = [name, str(seed), rate(scores['all']), rate(scores['all'], True)]
        cells += [rate(scores['lesson'][str(i)]) for i in final_exam.STAGES]
        return '| ' + ' | '.join(cells) + ' |'

    lines.append(overall_line('Oracle task majority', '—', baseline))
    arms = defaultdict(list)
    for r in rows:
        name = r['model']['model']
        lines.append(overall_line(name, r['model']['seed'], r['metrics']))
        arms[name].append(r['metrics'])
    lines += ['', '## Results by task', '',
              'Model columns give the mean accuracy over the available seeds for each architecture. '
              'The prompt count is per seed. Tasks that occur in multiple lessons are pooled. '
              'Complete group results below apply only to the matched subsets. '
              'The JSON summary preserves every seed and task separately.', '']
    for grouped in (False, True):
        if grouped:
            lines += ['', '### Complete matched groups', '',
                      'Each statement group has four members. Every other matched group has two.', '']
        cols = ['Task', 'Groups' if grouped else 'Questions', 'Oracle task majority']
        cols += [f'{k} ({len(v)} seeds)' if len(v)>1 else f'{k} (1 seed)' for k,v in arms.items()]
        lines += ['| ' + ' | '.join(cols) + ' |', '|---|' + '---:|'*(len(cols)-1)]
        for task, stats in sorted(baseline['task'].items()):
            n = stats['groups' if grouped else 'n']
            if not n:
                continue
            metric = 'group_exact' if grouped else 'exact'
            values = [task.replace('_', ' '), str(n), f"{stats[metric]:.1%}"]
            for by_seed in arms.values():
                avg = sum(m['task'][task][metric] for m in by_seed) / len(by_seed)
                values.append(f'{avg:.1%}')
            lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', 'Short-answer exact match excludes story modeling and open writing. '
              'It can reject a plausible paraphrase and rewards copying when the answer is present. '
              'The original social templates admit shortcuts. See the [curriculum review](../../../corpus_review.md).',
              '', '[Full metrics, baseline answers and hashes](summary.json)', '']
    return '\n'.join(lines)


def run(dev=False):
    digest = final_exam.sha(loader.DATA / 'manifest.json')
    manifest = json.loads((loader.DATA / 'manifest.json').read_text())
    models = cohort(dev, manifest, digest)
    if not models:
        print('No final primary checkpoints available yet.')
        return None
    split = 'val' if dev else 'test'
    context = inputs(manifest, digest, split)
    majority = train_majority(records('train', manifest))
    rows = list(records(split, manifest))
    if {r['lesson'] for r in rows} != set(final_exam.STAGES):
        raise ValueError('Expected all four QA lessons')
    baseline = summarize(rows, [majority[r['task']] == r['answer'] for r in rows])
    report = dict(split=split, inputs=context,
                  baseline=dict(name='oracle_task_train_majority', answers=majority, metrics=baseline),
                  checkpoints=[])
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    prepared = None
    for net, model in models:
        def compute():
            nonlocal prepared
            if prepared is None:
                prepared = prepare(rows)
            return predict(net, prepared)
        start = time.monotonic()
        metrics, reused = cached(folder, context, model, rows, compute)
        report['checkpoints'].append(dict(model=model, metrics=metrics))
        print(model['model'], model['seed'], 'cached' if reused else f'{time.monotonic()-start:.2f} s',
              metrics['all'], flush=True)
    examiner.write(folder / 'summary.json', report)
    (folder / 'README.md').write_text(markdown(report), encoding='utf8')
    print(folder / 'README.md')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', action='store_true', help='Use validation and currently available final models')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        run(args.dev)
    except final_exam.Locked as error:
        parser.exit(2, f'QA exam locked. {error}\n')
