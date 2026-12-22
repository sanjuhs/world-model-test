"""Passage sensitivity for frozen Phase 0 decoders on v1 validation QA only.

Run .venv/bin/python -B -m positive_lab.phase0_evidence --seed 101.
The comparison is supplementary and cannot unlock training at larger scale.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from . import evidence_check as evidence, phase0_train as train, qa_exam as qa

OUT = qa.RUNS / 'phase0_evidence'


def validation():
    path = qa.loader.DATA / 'manifest.json'
    digest = train.digest(path)
    if digest != train.MANIFEST:
        raise ValueError('Expected the v1 corpus')
    manifest = json.loads(path.read_text())
    inputs = qa.inputs(manifest, digest, 'val')
    for source in [Path(__file__), Path(evidence.__file__), Path(train.__file__),
                   qa.ROOT / 'phase0_model.py']:
        inputs['source_sha256'][source.name] = train.digest(source)
    rows = list(qa.records('val', manifest))
    prepared = evidence.prepare(rows)
    inputs['prompts_sha256'] = prepared.fingerprint
    return rows, prepared, inputs


def _score(exit_model, batch):
    """Return unrestricted greedy hits and log probability of each whole answer."""
    rows = qa.examiner.score(exit_model, *batch, batch_size=qa.BATCH)
    hits = [r['greedy_exact'][-1] for r in rows]
    logp = [r['logp'][r['answer']][-1] for r in rows]
    if not all(map(math.isfinite, logp)):
        raise ArithmeticError('Nonfinite answer score')
    return hits, logp


def _contrast(rows, full, control, indices):
    """Only compare on the same questions, preserving question multiplicity."""
    hits, original_lp = full
    changed, control_lp = control
    result = evidence._compare(rows, hits, changed, indices)
    gain = [original_lp[i] - p for i, p in zip(indices, control_lp, strict=True)]
    if not gain:
        raise ValueError('Empty passage comparison')
    result['all']['logp_gain'] = math.fsum(gain) / len(gain)
    return result


def _assignment_pairs(rows, prepared, full, swapped):
    """An unordered pair has two passages, two answers and the identical question."""
    hit, lp = full
    _, other_lp = swapped
    partners = {(i, j): k for k, (i, j) in enumerate(prepared.swap_pairs)
                if prepared.prompt_lengths[i] == prepared.prompt_lengths[j]}
    if not partners or any((j, i) not in partners for i, j in partners):
        raise ValueError('Expected swaps in both directions')
    n = correct = prefer = 0
    for (i, j), k in partners.items():
        if i >= j:
            continue
        if (rows[i]['question'] != rows[j]['question'] or rows[i]['answer'] == rows[j]['answer']
                or rows[i]['context'] == rows[j]['context']):
            raise ValueError('Invalid assignment change')
        n += 1
        correct += int(hit[i] and hit[j])
        # Swap (i,j) scores answer i under passage j. Compare both candidate
        # answers for each passage, requiring preference to reverse strictly.
        prefer += int(lp[i] > other_lp[partners[j, i]] and lp[j] > other_lp[k])
    return dict(n=n, both_correct=correct, both_preferred=prefer)


@torch.inference_mode()
def evaluate(net, data=None):
    rows, prepared, _ = validation() if data is None else data
    if evidence._fingerprint(rows) != prepared.fingerprint:
        raise ValueError('Validation records do not match prepared prompts')
    training = net.training
    try:
        model = qa.social_exam.FinalExit(net)
        full, blank, shuffled, swapped = [_score(model, b) for b in (
            prepared.full, prepared.question_only, prepared.shuffled, prepared.swaps)]
    finally:
        net.train(training)
    return dict(
        full=qa.summarize(rows, full[0]),
        blank=_contrast(rows, full, blank, range(len(rows))),
        shuffled=_contrast(rows, full, shuffled, [i for i, _ in prepared.shuffle_pairs]),
        assignments=_assignment_pairs(rows, prepared, full, swapped))


def markdown(report):
    sample = report['results'][0]['scores']
    all_n = sample['full']['all']['n']
    matched_n = sample['shuffled']['all']['n']
    pairs = sample['assignments']['n']
    lines = [
        '# Does changing the passage change the answer?', '',
        f'Each frozen decoder answered {all_n:,} validation questions with and without the passage. '
        f'For {matched_n:,} of those questions, we also replaced the passage with one from a different '
        'group in the same lesson and task, preserving prompt length. The question and target answer '
        'stayed fixed. Exact match requires every token through punctuation and end of sequence.', '',
        '| Model | Seed | Full | Blank | Matched | Shuffled | Matched − shuffled | Log probability gain |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in report['results']:
        scores = row['scores']
        b, m = scores['blank']['all'], scores['shuffled']['all']
        lines.append(f"| {row['kind']} | {row['seed']} | {b['full_exact']:.2%} | {b['control_exact']:.2%} "
                     f"| {m['full_exact']:.2%} | {m['control_exact']:.2%} | {100*m['delta']:+.2f} pp "
                     f"| {m['logp_gain']:+.4f} |")
    lines += ['', 'Positive gain means the original passage increased the log probability of the '
              'entire reference answer, in nats per question. A shuffled passage may be irrelevant '
              'or still support the original answer. Removing the passage also changes prompt length.', '',
              '## When the answer must change', '',
              f'Each of {pairs} equal-length pairs uses the same question with two passages that require '
              'different answers. Both correct requires exact generation under both assignments. '
              'Both preferred requires a higher probability for the correct answer than for the other '
              'answer on each passage. Ties fail. This second measure can reveal a preference even when '
              'the decoder generates neither answer. Some pairs share passages.', '',
              '| Model | Seed | Both correct | Both preferred | Whole groups correct |',
              '|---|---:|---:|---:|---:|']
    for row in report['results']:
        scores = row['scores']
        a, f = scores['assignments'], scores['full']['all']
        lines.append(f"| {row['kind']} | {row['seed']} | {a['both_correct']}/{a['n']} "
                     f"| {a['both_preferred']}/{a['n']} | {f['group_hits']}/{f['groups']} |")
    lines += ['', 'Whole groups require every original assignment, including unequal lengths. '
              'Copying and template cues can also produce passage sensitivity. This supplementary '
              'validation probe does not determine eligibility to scale.', '']
    if report['missing']:
        lines += ['Incomplete cohort. Missing ' + ', '.join(report['missing']) + '.', '']
    lines += ['[Results and input hashes](results.json) · [Scoring](../../phase0_evidence.py) · '
              '[Passage matching](../../evidence_check.py)', '']
    return '\n'.join(lines)


def run(seed=101):
    data = validation()
    report = dict(inputs=data[2], results=[], missing=[])
    for kind in train.KINDS:
        path = train.OUT / f'{kind}_{seed}.pt'
        if not (path.is_file() and path.with_suffix('.json').is_file()):
            report['missing'].append(f'{kind} seed {seed}')
            continue
        net, rec = train.load(kind, seed)
        scores = evaluate(net, data)
        report['results'].append(dict(kind=kind, seed=seed, checkpoint_sha256=rec['sha256'],
                                      scores=scores))
        print(kind, scores['shuffled']['all'], scores['assignments'], flush=True)
    if not report['results']:
        raise ValueError('No final Phase 0 checkpoints available')
    OUT.mkdir(exist_ok=True, parents=True)
    train.p.write_json(OUT / 'results.json', report)
    tmp = OUT / 'README.pending'
    tmp.write_text(markdown(report))
    tmp.replace(OUT / 'README.md')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=101)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(parser.parse_args().seed)
