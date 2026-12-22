"""Compare the three frozen seed-101 arms under the prespecified Phase 1.5 screen."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import torch

from . import phase15_score as scoring, phase1_compare as previous
from .progression import write_json

ROOT = scoring.ROOT
ARMS = scoring.ARMS
NAMES = dict(baseline='Ordinary loss', answer='Answer weighting', contrast='Contrastive loss')
LABELS = ('correct', 'reversed', 'unchanged', 'other_change', 'tied')


def hit_interval(hits, n):
    """Exact quantiles for the empirical bootstrap of a binary hit count."""
    if not 0 <= hits <= n or n <= 0:
        raise ValueError('Invalid hit count')
    p = hits / n
    probs = [math.comb(n, k) * p**k * (1-p)**(n-k) for k in range(n+1)]
    if not math.isclose(math.fsum(probs), 1., abs_tol=1.e-12):
        raise ArithmeticError('Resampling distribution did not normalize')
    def quantile(q):
        cumulative = 0.
        for k, mass in enumerate(probs):
            cumulative += mass
            if cumulative >= q:
                return k
        raise AssertionError('Missing quantile')
    return dict(hits=hits, n=n, zero_probability=probs[0], ci=[quantile(.025), quantile(.975)])


def gate(row, control_ppl):
    conditions = dict(families=row['families'] >= 4, v1_pairs=row['v1_pairs'] >= 4,
                      prose=row['prose_ppl'] <= control_ppl)
    return dict(passed=all(conditions.values()), conditions=conditions,
                families=hit_interval(row['families'], 306),
                v1_pairs=hit_interval(row['v1_pairs'], 139))


def winner(rows):
    if [r['arm'] for r in rows] != list(ARMS):
        raise ValueError('Missing or unordered seed-101 arms')
    def rank(r):
        x, y = Fraction(r['families'], 306), Fraction(r['v1_pairs'], 139)
        return (min(x, y), x+y, -r['prose_ppl'])
    candidates = [r for r in rows[1:] if r['gate']['passed']]
    if not candidates:
        return None
    if len(candidates) > 1 and rank(candidates[0]) == rank(candidates[1]):
        raise ValueError('Exact tie after all three ranking criteria')
    return max(candidates, key=rank)['arm']


def repetition(samples):
    repeated = total = 0
    for sample in samples:
        ids = sample['generated_ids']
        if sample['ended']:
            ids = ids[:-1]
        triples = list(zip(ids, ids[1:], ids[2:]))
        repeated += len(triples) - len(set(triples))
        total += len(triples)
    return dict(repeated=repeated, total=total, fraction=repeated/total if total else None)


def compact(raw, rec):
    all_qa = raw['v2']['by_source']['all']
    return dict(
        arm=raw['arm'], seed=raw['spec']['seed'], kind=raw['spec']['kind'],
        sha256=raw['sha256'], initial=raw['initial'], supervision=rec.get('supervision'),
        language=raw['language'], prose_ppl=raw['language']['prose']['ppl'],
        overall_ppl=raw['language']['all']['ppl'], answer_ce=raw['answer_ce'],
        exact=all_qa['correct'], families=all_qa['exact_families'],
        v1_pairs=raw['v1_swaps']['both_correct'], v1_preferred=raw['v1_swaps']['both_preferred'],
        v1_shuffled=raw['v1_shuffled'], v2_pairs=all_qa['exact_pairs'],
        choice=all_qa['forced_hits'], choice_families=all_qa['forced_families'],
        choice_pairs=all_qa['pair_choice']['correct'], pair_choice=all_qa['pair_choice'],
        two_way=all_qa['two_way'], binary_choice=all_qa['binary_choice'],
        constant_choice=all_qa['constant_choice'], reversed=all_qa['two_way']['reversed'],
        unchanged=all_qa['two_way']['unchanged'], blind_exact=all_qa['blind_exact'],
        blind_choice=all_qa['blind_choice'], repeated_complete=all_qa['repeated_complete'],
        repeated_known=all_qa['same_answer_families'], censored=all_qa['censored'],
        by_source=raw['v2']['by_source'], same_order=raw['v2']['same_order'],
        exact_family_ids=raw['exact_families'],
        exact_v1_pair_ids=[p['ids'] for p in raw['v1_pairs'] if p['exact']],
        exact_v2_pair_ids=[[g['ids'][i] for i in p['indices']] for g in raw['v2']['groups']
                           for p in g['pairs'] if p['exact']],
        samples=raw['samples'], repetition=repetition(raw['samples']), health=raw['health'])


def matched_outcomes(left, right):
    if left.keys() != right.keys() or not left:
        raise ValueError('Unmatched comparison units')
    gained = sum(left[k] and not right[k] for k in left)
    lost = sum(right[k] and not left[k] for k in left)
    return dict(n=len(left), gained=gained, lost=lost, net=gained-lost,
                retained=sum(right[k] and left[k] for k in left))


def contrast(new, reference):
    pairs = [new, reference]
    interval = previous.document_interval(*[[r['documents']] for r in pairs])
    delta = new['language']['prose']['ce'] - reference['language']['prose']['ce']
    if abs(interval['estimate']-delta) > 1.e-9:
        raise ValueError('Document loss mismatch')
    groups = [r['v2']['groups'] for r in pairs]
    matrix = {k:{v:0 for v in LABELS} for k in LABELS}
    for edited, control in zip(*groups, strict=True):
        if any(edited[k] != control[k] for k in ('family', 'answers', 'source', 'ids')):
            raise ValueError('Mismatched validation families')
        if len(edited['ids']) == 2:
            matrix[control['pairs'][0]['choice']][edited['pairs'][0]['choice']] += 1
    return dict(
        left=new['arm'], right=reference['arm'], prose=interval,
        relative_prose_ppl=math.expm1(delta),
        source_ce={source:new['language'][source]['ce'] - reference['language'][source]['ce']
                   for source in reference['language']},
        families=matched_outcomes(*[{g['family']:all(i == a for i,a in enumerate(g['greedy']))
                                    for g in rows} for rows in groups]),
        v1_pairs=matched_outcomes(*[{tuple(p['ids']):p['exact'] for p in r['v1_pairs']} for r in pairs]),
        v2_pairs=matched_outcomes(*[{tuple(g['ids'][i] for i in p['indices']):p['exact']
                                    for g in rows for p in g['pairs']} for rows in groups]),
        prompt_transitions=scoring.errors.transition(groups[1], groups[0]),
        two_way_transitions=matrix)


def assemble():
    summaries, raw, digests = [], {}, {}
    signature = scoring.provenance()
    for arm in ARMS:
        path = scoring.destination(arm)
        r = raw[arm] = json.loads(path.read_text())
        _, rec = scoring.checkpoint(arm)
        scoring.old.check(r, rec)
        digests[path.name] = scoring.old.train.digest(path)
        if (r['arm'] != arm or r['audit_sources'] != signature or r['spec'].get('arm', 'baseline') != arm
                or r['initial'] != rec['initial'] or r['initial'] != raw['baseline']['initial']
                or any(r['spec'][k] != v for k, v in raw['baseline']['spec'].items())):
            raise ValueError('Unmatched provenance')
        if arm == 'baseline':
            prior = json.loads(scoring.CONTROL.read_text())
            if any(r[k] != value for k, value in prior.items()):
                raise ValueError('Phase 1 control mismatch')
        full = scoring.diagnostic(r['v2']['groups'])
        scoring.errors.verify(full, r['qa']['all'])
        if full != r['v2']['by_source']['all'] or full['blind_whole'] != 0:
            raise ValueError('Invalid QA comparison')
        row = compact(r, rec)
        if (len(row['exact_v1_pair_ids']) != row['v1_pairs'] or len(row['exact_v2_pair_ids']) != row['v2_pairs']
                or len(row['exact_family_ids']) != row['families'] or row['two_way']['pairs'] != 294):
            raise ValueError('Incomplete matched outcomes')
        summaries.append(row)
    baseline = summaries[0]
    if baseline['families'] or baseline['v1_pairs'] or len({r['sha256'] for r in summaries}) != len(ARMS):
        raise ValueError('Unexpected baseline or duplicate checkpoint')
    for row in summaries:
        row['gate'] = gate(row, baseline['prose_ppl'])
    comparisons = {arm:contrast(raw[arm], raw['baseline']) for arm in ARMS[1:]}
    result = winner(summaries)
    return dict(rows=summaries, comparisons=comparisons, contrast_vs_answer=contrast(raw['contrast'],raw['answer']),
                winner=result, passed=result is not None, control_reproduced=True,
                source_sha256=scoring.old.train.digest(Path(__file__)), score_sha256=digests)


def markdown(doc):
    rows, comparisons = doc['rows'], doc['comparisons']
    baseline = rows[0]
    decision = (f"Advance {NAMES[doc['winner']].lower()} to paired replication." if doc['passed'] else
                'Neither intervention qualifies for replication.')
    lines = ['# Phase 1.5 language comparison', '', f'**{decision}** Width and training budget remain fixed.', '',
             'Signed ReLU, seed 101, 10,000,536 ordinary training targets, 7,002 matched updates. '
             'All three runs started with the same weights. The ordinary-loss checkpoint reproduced every '
             'archived Phase 1 score, document loss, QA decision and continuation exactly. Validation only.', '',
             'Answer weighting counts each answer token ten times, including punctuation and the end '
             'marker. Contrastive training adds a ranking loss over answers to related training passages. '
             f"It ran {rows[2]['supervision']['negative_sequences']:,} extra distractor sequences covering "
             f"{rows[2]['supervision']['extra_positions']:,} additional input positions. The other arms "
             'use no distractor passes. All results below use ordinary unweighted scoring.', '',
             f"The [screen](../../PHASE15.md) requires at least 4 whole v2 families, 4 both-correct v1 pairs "
             f"and prose perplexity no higher than the control ({baseline['prose_ppl']:.12f}, compared at full precision). "
             'A hit requires unrestricted greedy generation of the entire correct answer through punctuation '
             'and the end token. Every version of a family must pass.', '',
             '| Arm | Prose PPL | Overall PPL | v2 exact /636 | Families /306 | v2 pairs /366 | v1 pairs /139 | Screen |',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for row in rows:
        arm = row['arm']
        labels = dict(families='v2 families', v1_pairs='v1 pairs', prose='prose')
        failures = [labels[k] for k, ok in row['gate']['conditions'].items() if not ok]
        state = 'Reference' if arm=='baseline' else 'Pass' if not failures else 'Missed ' + ', '.join(failures)
        lines.append(f"| [{NAMES[arm]}](scores/{arm}.json) | {row['prose_ppl']:.4f} | "
                     f"{row['overall_ppl']:.4f} | {row['exact']} | {row['families']} | {row['v2_pairs']} | "
                     f"{row['v1_pairs']} | {state} |")
    lines += ['', 'Each v1 pair holds the question fixed and changes the correct answer at equal prompt length. '
              'The v2 set contains 294 two-way families and 12 four-way families. Each four-way family '
              'contributes six pairs. Pairs can share prompts.', '',
              '## Paired prose and exact changes', '',
              'The cross-entropy change is intervention minus control in nats per token. The central 95% '
              'interval resamples the same 740 prose documents 10,000 times, keeping the trained weights '
              'fixed. Negative values favor the intervention. The final two columns give central 95% '
              'empirical resampling intervals in hit counts. Shared templates and overlapping pairs '
              'make them descriptive.', '',
              '| Arm | Prose ΔCE | 95% interval | PPL change | v2 pairs gained / lost | Families | v1 pairs |',
              '|---|---:|---|---:|---:|---:|---:|']
    for row in rows[1:]:
        c = comparisons[row['arm']]
        p = c['prose']
        lo, hi = p['ci']
        lines.append(f"| {NAMES[row['arm']]} | {p['estimate']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | "
                     f"{c['relative_prose_ppl']:+.2%} | {c['v2_pairs']['gained']} / {c['v2_pairs']['lost']} | "
                     f"{row['gate']['families']['ci']} | {row['gate']['v1_pairs']['ci']} |")
    lines += ['', '## Does the answer follow the passage?', '',
              'Choice ranks complete candidate answers by summed log probability including the end token. '
              'The model receives no candidate list. Correct and reversed require opposite choices in the '
              'two directions. An unchanged choice picks the same answer after the passage edit. '
              'The question-only control sees one prompt per family. It can earn at most one hit per family.', '',
              '| Arm | Choice /636 | Whole choice /306 | Choice pairs /366 | Two-way correct | Reversed | Unchanged | Tied | Question-only exact /636 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        q = r['two_way']
        lines.append(f"| {NAMES[r['arm']]} | {r['choice']} | {r['choice_families']} | {r['choice_pairs']} | "
                     f"{q['correct']} | {q['reversed']} | {q['unchanged']} | {q['tied']} | {r['blind_exact']} |")
    lines += ['', 'The four directional counts cover the 294 two-way families. The linked scores include '
              'every pair, raw margins, family answers, predictions and question-only outcomes.', '',
              '### When candidate words stay in the same order', '',
              'In the same 200 families as the Phase 1 mention audit, each answer word occurs once in '
              'each passage, with unchanged relative order. First and last count a fixed preference '
              'for the earlier or later mention across both passages. A correct switch tracks the edit.', '',
              '| Arm | First | Last | Correct switch | Reversed switch | Other | Both generated |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        keys = ('choice_first','choice_last','choice_correct','choice_reversed','choice_unmatched','greedy_correct')
        values = ' | '.join(str(r['same_order'].get(k,0)) for k in keys)
        lines.append(f"| {NAMES[r['arm']]} | {values} |")
    lines += ['', '### Greedy repetition and source checks', '',
              'Complete repeats count a single identical generated sequence through the end token on every '
              'passage of a family. Known repeats require that sequence to be one of the candidates. '
              'The independent generation check stops after 16 new tokens. Capped outputs cannot qualify '
              'as complete repeats. Every candidate fits within this limit.', '',
              '| Arm | Repeated /306 | Known repeats | Capped /636 | Wrong candidate | Outside candidates | v1 matched / shuffled exact |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        q, v = r['by_source']['all'], r['v1_shuffled']
        lines.append(f"| {NAMES[r['arm']]} | {r['repeated_complete']} | {r['repeated_known']} | "
                     f"{r['censored']} | {q['wrong_alternative']} | {q['outside']} | "
                     f"{v['full_hits']} / {v['control_hits']} of {v['n']} |")
    lines += ['', '| Arm | Source | Exact | Whole families | Both exact | Whole choice | Question-only exact |',
              '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        for source in scoring.old.QA.SOURCES:
            q = r['by_source'][source]
            lines.append(f"| {NAMES[r['arm']]} | {source} | {q['correct']}/{q['n']} | "
                         f"{q['exact_families']}/{q['groups']} | {q['exact_pairs']}/{q['pair_choice']['pairs']} | "
                         f"{q['forced_families']}/{q['groups']} | {q['blind_exact']}/{q['n']} |")
    lines += ['', '## Validation perplexity by source', '',
              '| Source | Tokens | Ordinary loss | Answer weighting | Contrastive loss |',
              '|---|---:|---:|---:|---:|']
    for source in (*scoring.old.PROSE, 'grounded', 'math', *scoring.old.QA.SOURCES):
        vals = ' | '.join(f"{r['language'][source]['ppl']:.3f}" for r in rows)
        lines.append(f"| {source} | {baseline['language'][source]['tokens']:,} | {vals} |")
    lines += ['', '## Unfiltered greedy continuations', '',
              'The four Phase 1 prompts are unchanged. Each continuation stops at the end token or '
              '48 generated tokens. The repetition fraction counts repeated three-token sequences '
              'after their first occurrence, within each continuation, excluding the end marker. '
              'These samples do not affect the screen.', '']
    for r in rows:
        g = r['repetition']
        lines += [f"### {NAMES[r['arm']]}", '', f"{g['repeated']} of {g['total']} generated trigrams repeated.", '']
        for sample in r['samples']:
            lines += [f"**{sample['prompt']}**", '', '~~~text', sample['completion'], '~~~', '']
    lines += ['[All comparisons and exact hit IDs](language.json) · [Evaluation](../../phase15_score.py) · '
              '[Decision rules](../../phase15_score_report.py)', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--follow', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    while args.follow and not all(scoring.destination(a).exists() for a in ARMS):
        time.sleep(5)
    result = assemble()
    write_json(ROOT/'language.json', result)
    tmp = ROOT/'LANGUAGE.pending'
    tmp.write_text(markdown(result))
    tmp.replace(ROOT/'LANGUAGE.md')
    print('Replication winner', result['winner'])
