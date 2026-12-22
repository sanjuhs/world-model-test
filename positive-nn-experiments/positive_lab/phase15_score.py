"""Replay the original scoring protocol, then audit every matched answer change."""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
from itertools import combinations
import json
from pathlib import Path
import time

import torch

from . import phase1_score as old, phase1_qa_errors as errors, phase1_mentions as mentions
from .progression import RUNS, write_json

ROOT = RUNS / 'phase15'
OUT = ROOT / 'scores'
ARMS = ('baseline', 'answer', 'contrast')
CONTROL = old.OUT / 'relu_signed_101.json'
ARCHIVED_ERRORS = errors.OUT / 'v2_relu_signed_101.json'
MAX_TOKENS = 16


def provenance():
    return {**old.signature(), **{p.name:old.train.digest(p) for p in (
        Path(__file__), Path(errors.__file__), Path(mentions.__file__), CONTROL, ARCHIVED_ERRORS)}}


def checkpoint(arm):
    if arm not in ARMS:
        raise ValueError('Unknown arm')
    if arm == 'baseline':
        return old.train.load('relu_signed', 101)
    from . import phase15_train
    return phase15_train.load(arm)


def destination(arm):
    return OUT / f'{arm}.json'


def direction(left, right, i, j):
    """Classify winners in the full family. Four-way switches can choose other answers."""
    if left is None or right is None:
        return 'tied'
    if left == right:
        return 'unchanged'
    if (left, right) == (i, j):
        return 'correct'
    if (left, right) == (j, i):
        return 'reversed'
    return 'other_change'


def pair_detail(row):
    n = len(row['ids'])
    if n not in (2, 4) or len(set(row['answers'])) != n:
        raise ValueError('Invalid family')
    pairs = []
    for i, j in combinations(range(n), 2):
        p, q = row['choice'][i], row['choice'][j]
        # A two-way comparison within a quartet is a separate diagnostic.
        x, y = (row['logp'][a][i] - row['logp'][a][j] for a in (i, j))
        restricted = direction(0 if x > 0 else 1 if x < 0 else None,
                               0 if y > 0 else 1 if y < 0 else None, 0, 1)
        change = direction(p, q, i, j)
        if n == 2 and restricted != change:
            raise ValueError('Binary winner and margin disagree')
        pairs.append(dict(indices=[i, j], exact=row['exact'][i] and row['exact'][j],
                          choice=change, binary_choice=restricted, margin_i_minus_j=[x, y]))
    return pairs


@torch.inference_mode()
def decode(net, prefixes):
    """Generate unrestricted suffixes, including responses outside the answer list."""
    outputs = [[] for _ in prefixes]
    pending = list(range(len(prefixes)))
    for _ in range(MAX_TOKENS):
        if not pending:
            break
        pending.sort(key=lambda i: len(prefixes[i]))
        remaining = []
        for first in range(0, len(pending), 32):
            batch = pending[first:first+32]
            ids = [torch.tensor((prefixes[i]+outputs[i])[-128:]) for i in batch]
            x = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=old.QA.PAD)
            state = net.encode(x)[0][-1][torch.arange(len(ids)), [len(q)-1 for q in ids]]
            for i, token in zip(batch, net.logits(state).argmax(-1).tolist(), strict=True):
                outputs[i].append(token)
                if token != old.QA.EOS:
                    remaining.append(i)
        pending = remaining
    return outputs


def verify_decodes(groups, jobs, generated):
    at = offset = 0
    for row in groups:
        n = len(row['ids'])
        tails = [suffix for _, suffix in jobs[offset:offset+n]]
        if max(map(len, tails)) > MAX_TOKENS:
            raise ValueError('Decoding cap shorter than a candidate')
        outputs = generated[at:at+n]
        match = [tails.index(seq) if seq in tails else None for seq in outputs]
        if match != row['greedy']:
            raise ValueError('Unrestricted decoding and prefix scores disagree')
        row['generated_ids'] = outputs
        row['repeated_complete'] = (outputs[0][-1] == old.QA.EOS and
                                    all(output == outputs[0] for output in outputs))
        at += n
        offset += n*(n+1)
    if at != len(generated) or offset != len(jobs):
        raise ValueError('Incomplete decode')


def choices(rows, field='choice'):
    counts = Counter(p[field] for r in rows for p in r['pairs'])
    return dict(pairs=sum(counts.values()), **{k: counts[k] for k in
                ('correct', 'reversed', 'unchanged', 'other_change', 'tied')})


def diagnostic(groups):
    binary = [g for g in groups if len(g['ids']) == 2]
    complete = sum(g['repeated_complete'] for g in groups)
    counts = errors.counts(groups)
    if counts['same_answer_families'] > complete:
        raise ValueError('Impossible number of repeated answers')
    return dict(**counts, repeated_complete=complete,
                censored=sum(seq[-1] != old.QA.EOS for g in groups for seq in g['generated_ids']),
                constant_choice=sum(None not in g['choice'] and len(set(g['choice'])) == 1 for g in groups),
                blind_exact=sum(sum(g['question_exact']) for g in groups),
                blind_choice=sum(g['question_choice'] is not None for g in groups),
                blind_whole=sum(all(g['question_exact']) for g in groups),
                exact_pairs=sum(p['exact'] for g in groups for p in g['pairs']),
                pair_choice=choices(groups), two_way=choices(binary),
                binary_choice=choices(groups, 'binary_choice'))


def same_order(groups):
    passages = {}
    for i in range(1, 5):
        with (old.train.DATA / f'val_{i}.jsonl').open() as stream:
            for row in map(json.loads, stream):
                if row['split'] != 'val':
                    raise ValueError('Invalid partition')
                if row['source'] in old.QA.SOURCES:
                    passages[row['id']] = row['prompt'].split('\nQ: ', 1)[0]
    cases = {}
    for group in groups:
        if len(group['answers']) == 2:
            a, b = [mentions.later_word(passages[i], group['answers']) for i in group['ids']]
            if a is not None and a == b:
                cases[group['family']] = a
    if len(cases) != 200:
        raise ValueError('Changed mention subset')
    return dict(mentions.count(groups, cases))


@torch.inference_mode()
def audit_v2(net, scored, baseline):
    _, (families, jobs) = old.prior.prepared_v2()
    predictions = old.QA.predictions(net, jobs)
    groups, summary = errors.classify(families, jobs, predictions)
    if summary != scored['qa']:
        raise ValueError('Inconsistent question totals')
    if baseline:
        archived = json.loads(ARCHIVED_ERRORS.read_text())
        if archived['spec']['sha256'] != scored['sha256'] or archived['groups'] != groups:
            raise ValueError('Control candidate predictions changed')
    details = old.QA.family_scores(families, predictions)
    prefixes, at = [], 0
    for row, group in zip(details, groups, strict=True):
        n = len(row['ids'])
        prefixes.extend(jobs[at+i*n][0] for i in range(n))
        at += n*(n+1)
        group.update(pairs=pair_detail(row), question_exact=row['question_exact'],
                     question_choice=row['question_choice'], logp=row['logp'],
                     question_logp=row['question_logp'])
    verify_decodes(groups, jobs, decode(net, prefixes))
    by_source = {}
    for source in ('all', *old.QA.SOURCES):
        selected = [g for g in groups if source == 'all' or g['source'] == source]
        info = diagnostic(selected)
        errors.verify(info, summary[source])
        by_source[source] = info
    info = by_source['all']
    if ((info['two_way']['pairs'], info['pair_choice']['pairs']) != (294, 366)
            or info['exact_pairs'] != scored['swaps']['exact_pairs']
            or info['pair_choice']['correct'] != scored['swaps']['choice_pairs']):
        raise ValueError('Changed pair totals')
    return dict(groups=groups, by_source=by_source, same_order=same_order(groups))


@torch.inference_mode()
def audit_v1(net, scored):
    """Recover identities of both-correct pairs, preserving the same-length subset."""
    evidence = old.prior.evidence
    rows, p, _ = old.prior.prepared_v1()
    final = evidence.qa.social_exam.FinalExit(net)
    full, actual = evidence._score(final, p.full)
    _, other = evidence._score(final, p.swaps)
    pair_jobs = {(i, j): k for k, (i,j) in enumerate(p.swap_pairs)
                 if p.prompt_lengths[i] == p.prompt_lengths[j]}
    pairs = []
    for (i, j), k in pair_jobs.items():
        if i >= j:
            continue
        a = actual[i] - other[pair_jobs[j, i]]
        b = other[k] - actual[j]
        choice = direction(0 if a > 0 else 1 if a < 0 else None, 0 if b > 0 else 1 if b < 0 else None, 0, 1)
        pairs.append(dict(ids=[rows[i]['id'], rows[j]['id']], group=rows[i]['group'],
                          task=rows[i]['task'], exact=bool(full[i] and full[j]), choice=choice))
    if scored['v1_swaps'] != dict(n=len(pairs), both_correct=sum(p['exact'] for p in pairs),
                                  both_preferred=sum(p['choice']=='correct' for p in pairs)):
        raise ValueError('Changed v1 pair totals')
    return pairs


def score(arm):
    OUT.mkdir(exist_ok=True, parents=True)
    path = destination(arm)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        net, rec = checkpoint(arm)
        sig = provenance()
        if path.is_file():
            cached = json.loads(path.read_text())
            if cached['sha256'] == rec['sha256'] and cached['audit_sources'] == sig:
                return cached
        old.prior.health._inputs()
        old.validation()
        control = arm == 'baseline'
        before = old.train.fingerprint(net)
        scored = old.evaluate(net, rec)
        if control and scored != json.loads(CONTROL.read_text()):
            raise ValueError('Expected exact Phase 1 control replay')
        v2 = audit_v2(net, scored, control)
        v1 = audit_v1(net, scored)
        if before != old.train.fingerprint(net):
            raise ValueError('Model changed during scoring')
        result = dict(**scored, arm=arm, audit_sources=sig, v1_pairs=v1, v2=v2,
                      initial=rec['initial'], common=rec['common'])
        write_json(path, result)
        print(arm, result['qa']['all']['whole_exact_hits'], result['v1_swaps'],
              result['language']['prose']['ppl'], flush=True)
        return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('arm', choices=ARMS)
    ap.add_argument('--follow', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.arm != 'baseline' and args.follow:
        from . import phase15_train
        path = phase15_train.path(args.arm)
        while not (path.is_file() and path.with_suffix('.json').is_file()):
            time.sleep(10)
    score(args.arm)


if __name__ == '__main__':
    main()
