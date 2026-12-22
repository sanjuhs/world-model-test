"""Evaluate stage-four checkpoints on the fixed matched social challenge.

Default evaluation is development only. Reserved scoring requires the entire
validated primary cohort, using the same lock as positive_lab.final_exam.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import time

import tokenizers
import torch

from curriculum import social_challenge as challenge
from . import examiner, final_exam
from .progression import ROOT, RUNS

OUT = RUNS / 'social_exam'
TAGS = ('growing64', 'tied64')
BATCH = 32


def primary_manifest():
    path = examiner.DATA / 'manifest.json'
    return json.loads(path.read_text()), final_exam.sha(path)


def models(tag, reserved):
    """Never open the challenge split to decide whether a run is allowed."""
    if tag not in TAGS:
        raise ValueError(tag)
    if reserved:
        if tag != final_exam.PRIMARY:
            raise final_exam.Locked('Reserved scoring is restricted to the primary cohort.')
        cohort = final_exam.unlock(*primary_manifest(), [])
        expected = {(k, s) for k in final_exam.KINDS for s in final_exam.SEEDS}
        if len(cohort) != 12 or {(m['model'], m['seed']) for _, m in cohort} != expected:
            raise final_exam.Locked('Expected exactly the twelve primary finals.')
        return cohort

    result = []
    if tag == final_exam.PRIMARY:
        manifest, digest = primary_manifest()
        for kind in final_exam.KINDS:
            for seed in final_exam.SEEDS:
                path = RUNS / tag / f'{kind}_{seed}_s4.pt'
                if path.is_file() and path.with_suffix('.json').is_file():
                    result.append(final_exam.complete(path, manifest, digest, primary=True))
    else:
        for path in sorted((RUNS / tag).glob('*_s4.pt')):
            result.append(tied_model(path))
    return result


def tied_model(path):
    from .tied_lm import TiedLM
    blob = path.read_bytes()
    cp = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    kind, seed, width, depth = (cp[k] for k in ('kind','seed','width','depth'))
    if (kind not in ('tied_B','tied_signed') or cp['stage'] != 4
            or path.stem != f'{kind}_{seed}_s4'):
        raise ValueError(f'Unexpected tied checkpoint {path.name}')
    net = TiedLM(kind, width, depth).eval()
    net.load_state_dict(cp['weights'], strict=True)
    if any(not torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError(f'Nonfinite weights in {path.name}')
    return net, dict(group='tied64', model=kind, seed=seed, width=width, depth=depth,
                     checkpoint_sha256=hashlib.sha256(blob).hexdigest())


def inputs(tag, split):
    root = challenge.OUTPUT
    manifest = json.loads((root / 'manifest.json').read_text())
    data = root / f'{split}.jsonl'
    hashes = {p.name: final_exam.sha(p) for p in (data, examiner.TOKENIZER)}
    if any(v != manifest['sha256'][k] for k, v in hashes.items()):
        raise ValueError('Challenge or tokenizer hash mismatch')
    rows = list(examiner.read_lines(data))
    if any(r['split'] != split or r['mode'] != 'qa' or
           r['prompt'] != f"{r['context']}\nQ: {r['question']}\nA:" for r in rows):
        raise ValueError('Unexpected split or prompt rendering')
    controls = challenge.audit(rows)
    if controls != manifest['splits'][split]:
        raise ValueError('Challenge controls changed')
    sources = [Path(__file__), Path(examiner.__file__), Path(final_exam.__file__),
               Path(challenge.__file__), ROOT/'network.py', ROOT/'progression.py',
               ROOT.parent/'curriculum'/'build.py', ROOT.parent/'curriculum'/'loader.py']
    if tag == 'tied64':
        sources.append(ROOT / 'tied_lm.py')
    context = dict(tag=tag, split=split, data_sha256=hashes, batch=BATCH,
                   source_sha256={p.name: final_exam.sha(p) for p in sources},
                   torch=str(torch.__version__), tokenizers=tokenizers.__version__)
    for r in rows:
        r['suite'] = 'social'
    return context, controls, rows


class FinalExit:
    """Share the examiner's causal answer scoring. Report only the fixed final exit."""
    def __init__(self, net):
        self.net = net.eval()

    def encode(self, x):
        states, _ = self.net.encode(x)
        return [states[-1]], None

    def logits(self, states):
        return self.net.logits(states)


def counts(scored, controls):
    metrics = {}
    for task in challenge.TASKS:
        batch = [r for r in scored if r['task'] == task]
        sets = defaultdict(list)
        for r in batch:
            sets[r['group']].append(r['forced'][-1])
        ref = controls[task]
        if (len(batch), len(sets)) != (ref['n'], ref['groups']):
            raise ValueError('Incomplete task coverage')
        exact = sum(r['greedy_exact'][-1] for r in batch)
        forced = sum(r['forced'][-1] for r in batch)
        all_correct = sum(all(flags) for flags in sets.values())
        metrics[task] = dict(n=len(batch), exact_hits=exact, greedy_exact=exact/len(batch),
                             forced_hits=forced, forced=forced/len(batch), groups=len(sets),
                             group_hits=all_correct, all_correct=all_correct/len(sets),
                             blind_hits=ref['word_bag_ceiling'],
                             blind_ceiling=ref['word_bag_ceiling']/len(batch),
                             blind_group_ceiling=0.)
    return metrics


def score(net, rows, jobs, controls):
    scored = examiner.score(FinalExit(net), rows, jobs, batch_size=BATCH)
    if any(not math.isfinite(v[-1]) for r in scored for v in r['logp'].values()):
        raise ArithmeticError('Nonfinite answer log probability')
    details = [dict(id=r['id'], task=r['task'], group=r['group'], family=r['family'],
                    answer=r['answer'], greedy_exact=r['greedy_exact'][-1], forced=r['forced'][-1],
                    logp={a: s[-1] for a, s in r['logp'].items()}) for r in scored]
    return dict(metrics=counts(scored, controls), rows=details)


def cached(folder, context, model, compute):
    key = hashlib.sha256(json.dumps([context, model], sort_keys=True).encode()).hexdigest()
    path = folder / f"{model['model']}_{model['seed']}_s4.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved['key'] == key:
            return saved['metrics'], True
    report = compute()
    examiner.write(path, dict(key=key, model=model, inputs=context, **report))
    return report['metrics'], False


def markdown(report):
    lines = [f"# Matched social challenge · {report['split']} · {report['tag']}", '',
             'Only the final exit at stage four is scored. Each row shows one checkpoint and one task.',
             '', '| Model | Seed | Task | Exact | Forced | Word count ceiling | Whole groups | Group ceiling |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    def display(n, total):
        return f'{n}/{total} ({n/total:.1%})'
    for ck in report['checkpoints']:
        meta = ck['model']
        for task, m in ck['metrics'].items():
            row = [meta['model'], str(meta['seed']), task.replace('_', ' ')]
            row.extend(display(m[metric], m['n']) for metric in ('exact_hits','forced_hits','blind_hits'))
            row.extend((display(m['group_hits'], m['groups']), '0%'))
            lines.append('| ' + ' | '.join(row) + ' |')
    lines.extend(['', 'Exact requires every greedy token through the period and EOS. '
                  'Forced choice ranks the summed conditional log probability of each complete answer. Ties fail.',
                  '', 'A whole group requires all four statement classifications or all eight location answers. '
                  'A deterministic rule that sees only token counts must return the same answer throughout each group. '
                  'Its ceiling is 25% or 50% on individual prompts and zero on whole groups. '
                  'The ceiling applies only to that restricted class of rules.',
                  '', 'Scene variants are related. These results measure performance on fixed templates. '
                  'The supplied belief cues can be read by a rule that tracks names and clause order.',
                  '', '[Counts, controls and hashes](summary.json)', ''])
    return '\n'.join(lines)


def run(tag='growing64', reserved=False):
    cohort = models(tag, reserved)
    if not cohort:
        print(f'No stage-four {tag} checkpoints ready.')
        return None
    split = 'reserved' if reserved else 'dev'
    context, controls, rows = inputs(tag, split)
    folder = OUT / tag / split
    folder.mkdir(parents=True, exist_ok=True)
    jobs = None
    report = dict(tag=tag, split=split, inputs=context, controls=controls, checkpoints=[])
    for net, model in cohort:
        def compute():
            nonlocal jobs
            if jobs is None:
                tokenizer = tokenizers.Tokenizer.from_file(str(examiner.TOKENIZER))
                jobs = examiner.prepare(tokenizer, rows)
            return score(net, rows, jobs, controls)
        start = time.monotonic()
        metrics, reused = cached(folder, context, model, compute)
        report['checkpoints'].append(dict(model=model, metrics=metrics))
        print(model['model'], model['seed'], 'cached' if reused else f'{time.monotonic()-start:.2f} s',
              flush=True)
    examiner.write(folder / 'summary.json', report)
    (folder / 'README.md').write_text(markdown(report), encoding='utf8')
    print(folder / 'README.md')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', choices=TAGS, default='growing64')
    parser.add_argument('--reserved', action='store_true', help='Requires all twelve validated primary finals')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        run(args.tag, args.reserved)
    except final_exam.Locked as error:
        parser.exit(2, f'Social exam locked. {error}\n')
