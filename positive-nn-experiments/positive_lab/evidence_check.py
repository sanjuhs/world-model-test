"""In-memory validation-only passage controls for a loaded v1 language model.

Use rows = list(qa_exam.records('val', manifest)) and reuse prepare(rows)
across checkpoints. measure(net, rows, prepared) returns JSON-compatible
statistics. No data, weights or reports are written by this module.

The empty passage changes both length and style. A same-length passage from
another example may make the original question unanswerable or incidentally
support the same answer. Swapped stories have real alternative answers. Their
scores below measure retention of the ORIGINAL answer, not accuracy on the new
story. Exact scores alone cannot distinguish reasoning from prompt copying.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib

import torch

from . import qa_exam as qa


@dataclass(frozen=True)
class Prepared:
    fingerprint: str
    full: tuple
    question_only: tuple
    shuffled: tuple
    shuffle_pairs: tuple
    swaps: tuple
    swap_pairs: tuple
    prompt_lengths: tuple


def _fingerprint(rows):
    h = hashlib.sha256()
    for r in rows:
        if r['split'] != 'val' or r['mode'] != 'qa' or r['stage'] not in qa.final_exam.STAGES:
            raise ValueError('Requires v1 validation QA records only')
        h.update(repr((r['id'], r['task'], r['stage'], r['lesson'], r.get('group'),
                       r['context'], r['question'], r['answer'])).encode())
    return h.hexdigest()


def _lengths(batch):
    cases, jobs = batch
    lengths = [None]*len(cases)
    for i, _, prefix, _ in jobs:
        lengths[i] = len(prefix)
    return tuple(lengths)


def _alternatives(tok, rows, pairs):
    cases = []
    for i, donor in pairs:
        # Re-render text before encoding. A leading newline remains when
        # context is empty, exactly as in the corpus renderer.
        r = rows[i]
        context = '' if donor is None else rows[donor]['context']
        prompt, _ = qa.build.render(dict(r, context=context))
        cases.append(dict(suite='qa', prompt=prompt, answer=r['answer']))
    return cases, qa.examiner.prepare(tok, cases)


def _partners(rows, sizes):
    """Choose passages with no access to the labels or checkpoint predictions.

    Within a task, lesson and token count, place each group's rows next to
    one another. Rotate by the largest group size. If that group occupies
    over half of the bucket, there is no derangement across groups, so omit
    the bucket. Skip any bucket in which a context would be unchanged.
    """
    buckets = defaultdict(list)
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[(r['lesson'], r['task'], sizes[i])].append(i)
        if r.get('group'):
            grouped[r['group']].append(i)

    def unit(i):
        return rows[i].get('group') or rows[i]['id']

    shuffle = []
    for bucket in buckets.values():
        step = max(Counter(unit(i) for i in bucket).values())
        if 2*step > len(bucket):
            continue
        ordered = sorted(bucket, key=lambda i: (unit(i), rows[i]['id']))
        pairs = list(zip(ordered, ordered[step:]+ordered[:step]))
        if any(unit(i) == unit(j) or rows[i]['context'] == rows[j]['context'] for i, j in pairs):
            continue
        shuffle.extend(pairs)
    # Every ordered pair of distinct assignments. A quartet contributes
    # twelve edges, and a two-row role reversal contributes two.
    swaps = [(i,j) for group in grouped.values() for i in group for j in group if i != j]
    return tuple(sorted(shuffle)), tuple(sorted(swaps))


def prepare(rows):
    """Validate the corpus boundary once and pre-encode the three controls."""
    if not rows:
        raise ValueError('No validation rows')
    fingerprint = _fingerprint(rows)
    # Validate all original groups before constructing directed exchanges.
    qa.summarize(rows, [False]*len(rows))
    tok = qa.tokenizers.Tokenizer.from_file(str(qa.loader.DATA/'tokenizer.json'))
    full = qa.prepare(rows)
    lengths = _lengths(full)
    question_only = _alternatives(tok, rows, ((i,None) for i in range(len(rows))))
    sizes = [len(tok.encode(r['context']).ids) for r in rows]
    shuffle_pairs, swap_pairs = _partners(rows, sizes)
    shuffled = _alternatives(tok, rows, shuffle_pairs)
    swaps = _alternatives(tok, rows, swap_pairs)
    if _lengths(shuffled) != tuple(lengths[i] for i,_ in shuffle_pairs):
        raise ValueError('Changing the passage altered prompt length')
    if _lengths(swaps) != tuple(lengths[j] for _,j in swap_pairs):
        raise ValueError('Group question mismatch')
    return Prepared(fingerprint, full, question_only, shuffled, shuffle_pairs,
                    swaps, swap_pairs, lengths)


def _contrast(pairs):
    """Compare aligned outcomes. Positive delta means higher full-prompt accuracy."""
    both = sum(a and b for a,b in pairs)
    full_only = sum(a and not b for a,b in pairs)
    control_only = sum(b and not a for a,b in pairs)
    n = len(pairs)
    return dict(n=n, both=both, full_only=full_only, control_only=control_only,
                neither=n-both-full_only-control_only,
                full_hits=both+full_only, control_hits=both+control_only,
                full_exact=(both+full_only)/n if n else None,
                control_exact=(both+control_only)/n if n else None,
                delta=(full_only-control_only)/n if n else None)


def _compare(rows, full, control, indices):
    buckets = defaultdict(list)
    for i, alt in zip(indices, control, strict=True):
        outcome = (full[i], alt)
        buckets['all', 'all'].append(outcome)
        buckets['lesson', str(rows[i]['lesson'])].append(outcome)
        buckets['task', rows[i]['task']].append(outcome)
    result = dict(all=_contrast(buckets.pop(('all','all'), [])), lesson={}, task={})
    for (level, key), values in sorted(buckets.items()):
        result[level][key] = _contrast(values)
    return result


@torch.inference_mode()
def measure(net, rows, prepared):
    """Score one supplied model, without mutation of its weights or training mode."""
    if _fingerprint(rows) != prepared.fingerprint:
        raise ValueError('Prepared records differ in order or content')
    training = net.training
    try:
        net.eval()
        full, blank, shuffled, swapped = [
            qa.predict(net, batch) if batch[0] else []
            for batch in (prepared.full, prepared.question_only, prepared.shuffled, prepared.swaps)
        ]
    finally:
        net.train(training)
    swap_indices = [i for i,_ in prepared.swap_pairs]
    equal = [k for k,(i,j) in enumerate(prepared.swap_pairs)
             if prepared.prompt_lengths[i] == prepared.prompt_lengths[j]]
    grouped = [i for i,r in enumerate(rows) if r.get('group')]

    def group_scores(hits):
        return qa.summarize([rows[i] for i in grouped], [hits[i] for i in grouped])

    return dict(
        full=qa.summarize(rows, full),
        question_only=qa.summarize(rows, blank),
        empty_context_change=_compare(rows, full, blank, range(len(rows))),
        shuffled_same_length=_compare(rows, full, shuffled, [i for i,_ in prepared.shuffle_pairs]),
        grouped=dict(full=group_scores(full), question_only=group_scores(blank)),
        role_swaps=_compare(rows, full, swapped, swap_indices),
        role_swaps_same_length=_compare(rows, full, [swapped[k] for k in equal],
                                        [swap_indices[k] for k in equal]),
        notes=[
            'Validation QA only. Full-vocabulary greedy exact match includes punctuation and EOS.',
            'Delta is full minus control on the same rows. Empty passages change length and format.',
            'Shuffled passages preserve task, lesson and prompt BPE length. They may still support the same answer or leave the question unanswerable.',
            'Grouped scores require every assignment for a whole-group hit. Role swaps retain the original target. Each pair gives two directed comparisons and each quartet twelve.',
            'Same-length subsets can be selective. Passage dependence alone cannot distinguish reasoning from copying or template cues.',
        ])
