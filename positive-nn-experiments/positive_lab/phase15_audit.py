"""Independent read-only supervision audit for the v2 wave-one training recipe.

Run from positive-nn-experiments with .venv/bin/python -B -m positive_lab.phase15_audit.
No test data or fitted weights enter this audit. The arithmetic check uses a
fresh untrained decoder in inference mode. It makes no parameter updates.
"""
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch

from curriculum import loader
from . import phase0_evidence as evidence, phase1_train as train, phase05_score as scoring
from . import phase15_data as study_data, phase15_loss as study_loss
from .progression import RUNS, write_json

OUT = RUNS / 'phase15' / 'audit'
SOURCES = ('comprehension', 'social')


def split(row):
    passage, qmark, rest = row['text'].rpartition('\nQ: ')
    q, amark, answer = rest.rpartition('\nA:')
    if not (qmark and amark and q and answer and row['mode'] == 'qa'):
        raise ValueError('Missing QA delimiter')
    return passage, q, answer


def paired(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['source'], r['family']].append(r)
    return groups


def read_v2(part, tok):
    """Locate QA suffixes independently from text, then verify the packed targets."""
    if part not in ('train_1', 'val_1', 'val_2', 'val_3', 'val_4'):
        raise ValueError('Outside audit scope')
    path = train.DATA / part
    data = np.memmap(path.with_suffix('.bin'), mode='r', dtype='<u2')
    cursor = 0
    rows = []
    with path.with_suffix('.jsonl').open() as src:
        for r in map(json.loads, src):
            if (r['offset'] != cursor or f"{r['split']}_{r['stage']}" != part
                    or (r['mode'] == 'qa') != (r['source'] in SOURCES)):
                raise ValueError('Incorrect wave, record or mode')
            y = data[cursor:cursor+r['tokens']]
            cursor += len(y)
            if r['mode'] != 'qa':
                continue
            _, q, a = split(r)
            if r['answer'] != a or r['prompt'] + a != r['text']:
                raise ValueError('Wrong answer boundary')
            prefix = tok.encode(r['prompt']).ids
            suffix = tok.encode(a).ids + [loader.EOS]
            if suffix[-2:] != tok.encode('.').ids + [loader.EOS]:
                raise ValueError('Unexpected terminal punctuation')
            (x, target), = loader.windows(y, 'qa', 128)
            if (target.tolist() != prefix + suffix or x.tolist() != [loader.BOS] + target[:-1].tolist()
                    or len(target) != len(y) or len(y) > 128):
                raise ValueError('Wrong teacher-forced alignment')
            rows.append(dict(source=r['source'], task=r['task'], family=r['family'], question=q,
                             prompt=prefix, answer=a, suffix=suffix, tokens=len(y), packed=y.tobytes()))
    if cursor != len(data):
        raise ValueError('Incomplete training stream')
    return rows


def branching(suffixes):
    """Branching targets have competing next tokens at the same answer prefix."""
    choices = defaultdict(set)
    for tail in suffixes:
        for j, token in enumerate(tail):
            choices[tuple(tail[:j])].add(token)
    return [[j for j in range(len(tail)) if len(choices[tuple(tail[:j])]) > 1] for tail in suffixes]


def family_stats(rows):
    groups = paired(rows)
    counts, forks, margins = Counter(), Counter(), []
    for group in groups.values():
        n = len(group)
        seqs = [r['suffix'] for r in group]
        prompts = [r['prompt'] for r in group]
        if (n != (4 if group[0]['task'] == 'statement' else 2)
                or len({(r['task'], r['question']) for r in group}) != 1
                or len({tuple(s) for s in seqs}) != n
                or len({tuple(s) for s in prompts}) != n):
            raise ValueError('Unbalanced or mismatched QA family')
        counts[f'families_{n}'] += 1
        counts['answer_prefix_shared'] += len({s[0] for s in seqs}) == 1
        counts['prompt_lengths_match'] += len(set(map(len, prompts))) == 1
        counts['prompt_token_bags_match'] += len({tuple(sorted(p)) for p in prompts}) == 1
        counts['tokens'] += sum(r['tokens'] for r in group)
        counts['suffix'] += sum(map(len, seqs))
        counts['extra_sequences'] += n*(n-1)
        counts['extra_positions'] += sum(len(p) + len(s) for i,p in enumerate(prompts)
                                         for j,s in enumerate(seqs) if i != j)
        counts['extra_suffix'] += (n-1)*sum(map(len, seqs))
        counts['max_candidate_length'] = max(counts['max_candidate_length'],
                                             max(map(len, prompts))+max(map(len, seqs)))
        for indices in branching(seqs):
            forks[indices[0]] += 1
            counts['branching_targets'] += len(indices)
        for i,j in combinations(range(n), 2):
            counts['pairs'] += 1
            counts['different_answer_length'] += len(seqs[i]) != len(seqs[j])
            if len(prompts[i]) == len(prompts[j]):
                last = max(k for k,(a,b) in enumerate(zip(prompts[i], prompts[j])) if a != b)
                start = next(k for k,(a,b) in enumerate(zip(seqs[i], seqs[j])) if a != b)
                margins.append(len(prompts[i])+start-last)
    counts['prompt'] = counts['tokens'] - counts['suffix']
    counts['content'] = counts['suffix'] - 2*len(rows)
    return dict(counts, rows=len(rows), families=len(groups), branch_index=dict(sorted(forks.items())),
                edit_distance_tokens=quantiles(margins), last_edit_beyond_8=sum(d>8 for d in margins),
                equal_length_pairs=len(margins), tasks=dict(Counter(r['task'] for r in rows)))


def quantiles(values):
    return dict(zip(('min','q25','median','q75','p95','max'),
                    np.quantile(values,[0,.25,.5,.75,.95,1]).tolist()))


def coefficients(targets, questions, suffix):
    out = {}
    for k, raw in [('answer', 9*suffix), ('contrast', 30*questions)]:
        weights = raw/targets
        nonempty = weights[questions>0]
        out[k] = dict(corpus=float(raw.sum()/targets.sum()), mean=float(weights.mean()),
                      active_mean=float(nonempty.mean()), distribution=quantiles(weights),
                      active_distribution=quantiles(nonempty),
                      top_decile_share=float(np.sort(weights)[-math.ceil(len(weights)*.1):].sum()/weights.sum()))
    return out


def batch_stats(rows):
    """Join packed gold bytes to the original verified Phase 1 minibatches."""
    by_target = {r['packed']:r for r in rows}
    if len(by_target) != len(rows):
        raise ValueError('Ambiguous QA targets')
    batches, grouped = [], defaultdict(list)
    for step, (x, y, lm) in enumerate(train.data()):
        valid = y != loader.IGNORE
        n = int(valid.sum())
        suffix = count = qa_tokens = 0
        if not lm.all():
            cursor = 0
            for i, length in enumerate(valid.sum(1).tolist()):
                modes = lm[cursor:cursor+length]
                cursor += length
                if modes.all():
                    continue
                if modes.any():
                    raise ValueError('Mixed modes within a record')
                r = by_target.pop(y[i,valid[i]].numpy().astype('<u2').tobytes())
                if x[i,:len(r['prompt'])+1].tolist() != [loader.BOS]+r['prompt']:
                    raise ValueError('Shifted prompt in training batch')
                grouped[r['source'],r['family']].append(step)
                count += 1
                suffix += len(r['suffix'])
                qa_tokens += length
        batches.append((n, count, suffix, qa_tokens))
    if by_target:
        raise ValueError('Incomplete training alignment')
    n, q, a, qa = np.array(batches).T
    return dict(steps=len(n), targets=int(n.sum()), questions=int(q.sum()), suffix=int(a.sum()),
                no_qa=int((q==0).sum()), all_qa=int((n==qa).sum()),
                co_batched_pairs=sum(i==j for steps in grouped.values() for i,j in combinations(steps,2)),
                question_counts={int(k):v for k,v in sorted(Counter(q).items())},
                per_step={k:quantiles(v) for k,v in [('targets',n),('questions',q),('suffix',a)]},
                coefficients=coefficients(n,q,a))


def support(train_qa, eval_qa, pairs):
    """Compare exact QA strings. Training contains no evaluation labels or candidate lists."""
    questions = {q for q,a in train_qa}
    answers = {a for q,a in train_qa}
    pair_hits = Counter(int(eval_qa[i][1] in answers)+int(eval_qa[j][1] in answers) for i,j in pairs)
    return dict(rows=len(eval_qa), questions_seen=sum(q in questions for q,a in eval_qa),
                answers_seen=sum(a in answers for q,a in eval_qa),
                exact_qa_seen=sum(row in train_qa for row in eval_qa),
                pairs=len(pairs), both_seen=pair_hits[2], one_seen=pair_hits[1], neither_seen=pair_hits[0])


def coverage(train_rows, validation):
    v1_rows, prepared, _ = evidence.validation()
    v1_pairs = [(i,j) for i,j in prepared.swap_pairs if i < j and
                prepared.prompt_lengths[i] == prepared.prompt_lengths[j]]
    v2_index = {r['packed']:i for i,r in enumerate(validation)}
    v2_pairs = [(v2_index[a['packed']], v2_index[b['packed']]) for group in paired(validation).values()
                for a,b in combinations(group,2)]
    if len(v1_pairs) != 139 or len(v2_pairs) != 366:
        raise ValueError('Unexpected validation pairs')
    v1_train = {split(r)[1:] for r in evidence.qa.records('train',json.loads((loader.DATA/'manifest.json').read_text()))}
    v2_train = {(r['question'],r['answer']) for r in train_rows}
    v1 = [split(r)[1:] for r in v1_rows]
    v2 = [(r['question'],r['answer']) for r in validation]
    results = {f'{training}_to_{evaluation}':support(src, val, pairs)
               for training, src in [('v1',v1_train),('wave1',v2_train)]
               for evaluation,val,pairs in [('v1',v1,v1_pairs),('v2',v2,v2_pairs)]}
    labels = {a for _, a in v2_train}
    tasks = defaultdict(Counter)
    for i,j in v1_pairs:
        task = v1_rows[i]['task']
        tasks[task]['pairs'] += 1
        tasks[task]['both_seen'] += int(v1[i][1] in labels and v1[j][1] in labels)
    results['v1_pairs_by_task_from_wave1'] = dict(tasks)
    return results


def incremental(net, x, y, qa):
    """Recompute every candidate one next token at a time with true prefixes."""
    base = torch.nn.functional.cross_entropy(net(x).flatten(0, 1), y.flatten())
    answer = contrast = 0.
    for i, p, gold, negatives in qa:
        scores = []
        for suffix in (gold, *negatives):
            prefix = x[i, :p+1].tolist()
            lp = 0.
            for token in suffix:
                lp += float(net(torch.tensor([prefix]))[0, -1].log_softmax(0)[token])
                prefix.append(token)
            scores.append(lp)
        answer -= scores[0]
        contrast -= float(torch.tensor(scores, dtype=torch.float64).log_softmax(0)[0])
    n = int((y != loader.IGNORE).sum())
    return dict(answer=float(base)+9*answer/n, contrast=float(base)+30*contrast/n)


@torch.inference_mode()
def check_objectives(rows):
    expected = {r['packed']:(len(r['prompt']), tuple(r['suffix']),
                             sorted(tuple(z['suffix']) for z in group if z is not r))
                for group in paired(rows).values() for r in group}
    stream, stats = study_data.data(True)
    samples, padded = {}, 0
    for step, (x, y, qa) in enumerate(stream, 1):
        lengths = [p+len(b) for _,p,_,neg in qa for b in neg]
        padded += len(lengths)*max(lengths, default=0)
        if 128 in lengths:
            samples.setdefault('limit', step)
        if {len(neg) for *_,neg in qa} == {1, 3}:
            samples.setdefault('mixed', step)
        for i,p,s,neg in qa:
            key = y[i, y[i] != loader.IGNORE].numpy().astype('<u2').tobytes()
            if expected.pop(key) != (p, s, sorted(neg)):
                raise ValueError('Candidate assignment changed')
            if any(s[0] == b[0] and len(s) != len(b) for b in neg):
                samples.setdefault('shared', step)
    if expected or len(samples) != 3:
        raise ValueError('Incomplete candidate replay')
    net = train.initialize('relu_signed', 101).eval()
    checks = []
    for key, step in samples.items():
        batch = stream[step-1]
        for arm, value in incremental(net, *batch).items():
            actual = study_loss.objective(net, *batch, arm)[0].item()
            if not math.isclose(actual, value, rel_tol=0., abs_tol=2.e-5):
                raise ValueError('Mismatched objective')
            checks.append(dict(case=key, step=step, arm=arm, batch=actual, incremental=value,
                               error=abs(actual-value)))
    return dict(supervision=stats, extra_padded_positions=padded, examples=checks)


def audit():
    scoring.validate_v2()
    train.specification('relu_signed',101)
    tok = Tokenizer.from_file(str(train.DATA/'tokenizer.json'))
    rows = read_v2('train_1',tok)
    val = [r for part in range(1,5) for r in read_v2(f'val_{part}',tok)]
    if paired(rows).keys() & paired(val).keys():
        raise ValueError('Shared QA family between training and validation')
    summary = family_stats(rows)
    steps = batch_stats(rows)
    if (summary['rows'] != steps['questions'] or summary['suffix'] != steps['suffix']
            or summary['max_candidate_length'] > 128):
        raise ValueError('Mismatch between packed targets, candidates and minibatches')
    replay = check_objectives(rows)
    if replay['supervision'] != dict(questions=summary['rows'], suffix=summary['suffix'],
                                     negative_sequences=summary['extra_sequences'],
                                     extra_positions=summary['extra_positions'],
                                     negative_suffix=summary['extra_suffix']):
        raise ValueError('Training metadata differs from independent counts')
    sources = [Path(__file__), train.p.ROOT/'PHASE15.md'] + [Path(m.__file__) for m in (
        loader, train, train.v2, train.p, scoring, evidence, evidence.evidence, evidence.qa,
        study_data, study_loss)]
    return dict(source_sha256={p.name:train.digest(p) for p in sources},
                v1_manifest=scoring.base.MANIFEST, v2_manifest=train.MANIFEST, shuffle=train.INDEX,
                training=summary, validation=family_stats(val), batches=steps, replay=replay,
                sources={s:family_stats([r for r in rows if r['source']==s]) for s in SOURCES},
                coverage=coverage(rows,val))


def report(data):
    t, v, b, replay = (data[k] for k in ('training','validation','batches','replay'))
    lines = ['# How often must the answer change?', '',
             f"V2 wave one contains **{t['branching_targets']:,} answer decisions among "
             f"{b['targets']:,} training targets ({t['branching_targets']/b['targets']:.3%})**. "
             'Each QA suffix has exactly one position where the same answer prefix allows a '
             'different next token in its family. Other tokens can also teach the task. This '
             'count alone cannot establish why a model succeeds or fails.', '',
             '| Target type | Wave 1 | V2 validation |',
             '|---|---:|---:|']
    for label, k in [('QA prompts','prompt'), ('Answers through punctuation and EOS','suffix'),
                     ('Answer content excluding the final period and EOS','content'),
                     ('Next-token decisions between family members','branching_targets')]:
        lines.append(f"| {label} | {t[k]:,} | {v[k]:,} |")
    lines += ['', 'Rows overlap. The suffix includes the content and the decision. Grounded and '
              'math text use ordinary language modeling. Only social and comprehension have QA labels.', '',
              '## What information distinguishes the answers?', '',
              f"All {t['families']:,} training families contain equal-length prompts with identical token "
              f"multisets and the same question. {t['families_2']:,} have two answers and "
              f"{t['families_4']:,} have four. The first answer token is shared in "
              f"{t['answer_prefix_shared']:,} training and {v['answer_prefix_shared']:,} validation families. "
              'A fixed answer for each question cannot solve a whole family. Predicting all variants '
              'requires sensitivity to token order, though a template shortcut could suffice.', '',
              '| Split | Changed pairs | Median distance | Range | Unequal suffix lengths |',
              '|---|---:|---:|---:|---:|']
    for label, r in [('Wave 1',t),('V2 validation',v)]:
        d = r['edit_distance_tokens']
        lines.append(f"| {label} | {r['pairs']:,} | {d['median']:.0f} | {d['min']:.0f}–{d['max']:.0f} "
                     f"| {r['different_answer_length']:,} |")
    lines += ['', 'Distance is the token-index difference from the last changed prompt token to '
              'the first changed answer token. The last eight inputs match at every such decision. '
              'Complete candidate likelihood can favor shorter answers. Each four-way family '
              'contributes six overlapping pairs.', '',
              '## How concentrated is the supervision?', '',
              f"Of {b['steps']:,} updates, {b['no_qa']:,} ({b['no_qa']/b['steps']:.1%}) have no QA "
              f"and {b['all_qa']} contain only QA. Only {b['co_batched_pairs']} changed pairs have both rows "
              'in the same minibatch. The contrast objective gets alternatives by family ID across batches.', '',
              '| Added coefficient | Corpus | Mean per step | Mean when active | 95th percentile | Maximum | Top 10% share |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for label, key in [('Answer, 9A/N','answer'), ('Contrast, 30Q/N','contrast')]:
        c = b['coefficients'][key]
        lines.append(f"| {label} | {c['corpus']:.4f} | {c['mean']:.4f} | {c['active_mean']:.4f} "
                     f"| {c['distribution']['p95']:.4f} | {c['distribution']['max']:.4f} | {c['top_decile_share']:.1%} |")
    lines += ['', 'A counts answer-suffix targets, Q counts questions and N counts all scored targets. '
              'Each coefficient multiplies the corresponding mean auxiliary loss. The corpus column '
              'pools tokens before division. The step columns weight each batch equally. The top decile '
              'is computed separately for each coefficient. Actual gradient magnitudes can differ.', '',
              '## How often did training include the expected answers?', '',
              '| Training QA | Validation QA | Questions seen | Answers seen | Pairs with both answers seen | Pairs with neither |',
              '|---|---|---:|---:|---:|---:|']
    for tr, name in [('v1','All v1'),('wave1','V2 wave 1')]:
        for target in ('v1','v2'):
            c = data['coverage'][f'{tr}_to_{target}']
            lines.append(f"| {name} | {target} | {c['questions_seen']:,}/{c['rows']:,} "
                         f"| {c['answers_seen']:,}/{c['rows']:,} | {c['both_seen']}/{c['pairs']} "
                         f"| {c['neither_seen']}/{c['pairs']} |")
    lines += ['', 'Seen means an exact question or answer string appears somewhere in the corresponding '
              'training QA. The string may also appear in prose or be composed from familiar tokens. '
              'The v1 benchmark restricts swaps to equal prompt lengths. Only statement classification '
              'has both v1 labels represented among v2 QA outputs. Task and output coverage are confounded. '
              'A shift in the answers expected can depress v1 scores, while most v2 pairs reuse both answers.', '',
              '## Integrity checks', '',
              f"Each QA record matched its packed targets and a single causal window. All "
              f"{t['extra_sequences']:,} alternatives fit within {t['max_candidate_length']} positions. "
              f"These require {t['extra_positions']:,} additional input positions "
              f"({replay['extra_padded_positions']:,} with padding), including "
              f"{t['extra_suffix']:,} scored distractor targets. "
              'Both training objectives were checked against incremental next-token scoring on an '
              'untrained decoder. The checks cover a full-length alternative, unequal answers with '
              'a common first token, and mixed two-way and four-way cases. Maximum absolute error '
              f"was {max(x['error'] for x in replay['examples']):.2g}. No weights were trained.", '',
              '[Detailed counts and hashes](results.json) · [Matched transfer analysis](TRANSFER.md) · '
              '[Code](../../../phase15_audit.py) · '
              '[Protocol](../../../PHASE15.md)', '',
              '    .venv/bin/python -B -m positive_lab.phase15_audit', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = audit()
    OUT.mkdir(exist_ok=True, parents=True)
    write_json(OUT/'results.json',result)
    (OUT/'README.md').write_text(report(result))
    print(report(result))
