"""Fixed development probes for growing language models, on one CPU thread.

Run from the project root with .venv/bin/python -m positive_lab.examiner.
Only validation data and the separate diagnostic prompts are used. Re-running
adds newly available checkpoints and reuses unchanged reports.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

from tokenizers import Tokenizer
import torch
from torch.nn.utils.rnn import pad_sequence

from curriculum.build import render
from curriculum.loader import BOS, DATA, EOS, PAD
from .progression import ProgressiveLM, RUNS

DIAGNOSTICS = DATA.parent / 'diagnostics.jsonl'
TOKENIZER = DATA / 'tokenizer.json'
VALIDATION = [DATA / f'val_{s}.jsonl' for s in range(1, 5)]
CONTRASTS = {'identify_item': 2, 'find_container': 2, 'preference_evidence': 2,
             'belief_location': 2, 'statement_kind': 4}
EXTRACTIVE = ('identify_item', 'find_container', 'belief_location')
ORDINARY = ('eng_article', 'object_kind')
LIMIT = 32  # groups per task, in a stable order independent of model predictions
SAMPLE = 8  # extra final-layer free decodes per validation task
MAX_NEW = 16


def read_lines(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def scenarios():
    """Construct an order-stable development set before reading any checkpoint."""
    rows = []
    for r in read_lines(DIAGNOSTICS):
        if r['prompt'] != render(r)[0]:
            raise ValueError('Diagnostic prompt differs from original')
        rows.append(dict(id=r['id'], suite='diagnostic', task=r['task'],
                         group=r['group'], prompt=r['prompt'], generate=True,
                         answer=r['answer'] if r['mode'] == 'qa' else None))
    if len(rows) != 129:
        raise ValueError('Expected all 129 original diagnostics')

    groups = {task: defaultdict(list) for task in CONTRASTS}
    easy = {task: [] for task in ORDINARY}
    for source in VALIDATION:
        for r in read_lines(source):
            if r['split'] != 'val':
                raise ValueError('Expected validation records')
            if r['task'] in groups and r.get('group'):
                groups[r['task']][r['group']].append(r)
            elif r['task'] in easy:
                easy[r['task']].append(r)

    def ordinary(r, suite, generate):
        prompt, suffix = render(r)
        if r['mode'] != 'qa' or prompt + suffix != r['text']:
            raise ValueError('Validation record does not match rendering')
        return dict(id=r['id'], suite=suite, task=r['task'], prompt=prompt,
                    generate=generate, answer=r['answer'])

    for task, by_group in groups.items():
        for i, (key, members) in enumerate(sorted(by_group.items())[:LIMIT]):
            labels = sorted({m['answer'] for m in members})
            if (len(members) != CONTRASTS[task] or len(labels) != len(members)
                    or len({m['question'] for m in members}) != 1):
                raise ValueError(f'Incomplete contrast group {key}')
            for m in members:
                if task in EXTRACTIVE and not set(labels) <= set(re.findall(r'\w+', m['context'])):
                    raise ValueError('Expected both answer options in the passage')
                rows.append(dict(ordinary(m, 'contrast', i * len(members) < SAMPLE),
                                 group=key, choices=labels))
    for task, members in easy.items():
        for i, m in enumerate(sorted(members, key=lambda x: x['id'])):
            row = ordinary(m, 'ordinary', i < SAMPLE)
            rows.append(row)
            if task == 'object_kind':
                # Same target and question. Remove the answer-bearing passage.
                if m['answer'] not in m['context']:
                    raise ValueError('Expected an extractive definition')
                rows.append(dict(row, suite='question_only', id=row['id'] + '-no-text',
                                 prompt=render(dict(m, context=''))[0]))
    for i, prompt in enumerate(('', 'Once upon a time', 'Betty kept a jar of sugar. Sam')):
        rows.append(dict(id=f'continuation-{i}', suite='continuation', task='story',
                         prompt=prompt, answer=None, generate=True))
    return rows


def encode_answer(tok, prompt, answer):
    """The leading space belongs to the answer. EOS is a scored token."""
    suffix = render(dict(context='', question='?', answer=answer))[1]
    before = tok.encode(prompt).ids
    full = tok.encode(prompt + suffix).ids
    if full[:len(before)] != before or tok.decode(full) != prompt + suffix:
        raise ValueError('BPE token crosses prompt boundary or fails round trip')
    if len(full) + 1 > 128:
        raise ValueError('Question and answer exceed the context window')
    return [BOS] + before, full[len(before):] + [EOS]


def prepare(tok, rows):
    jobs = []
    for i, r in enumerate(rows):
        if r['answer'] is not None:
            for label in r.get('choices', [r['answer']]):
                prefix, target = encode_answer(tok, r['prompt'], label)
                jobs.append((i, label, prefix, target))
    return sorted(jobs, key=lambda j: len(j[2]) + len(j[3]))


@torch.inference_mode()
def score(net, rows, jobs, batch_size=32):
    """One causal pass scores all tokens after A: at every intermediate exit.

    Exact match occurs iff every next-token argmax on the gold prefix is
    correct through EOS. By induction this is also greedy decoding accuracy.
    """
    results = [dict(row) for row in rows]
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start + batch_size]
        sources, targets, owners, columns = [], [], [], []
        for j, (_, _, prefix, target) in enumerate(batch):
            sources.append(torch.tensor(prefix + target[:-1]))
            targets.extend(target)
            owners.extend([j] * len(target))
            columns.extend(range(len(prefix)-1, len(prefix)-1+len(target)))
        x = pad_sequence(sources, batch_first=True, padding_value=PAD)
        y = torch.tensor(targets)
        owner, col = torch.tensor(owners), torch.tensor(columns)
        states, _ = net.encode(x)
        sums, exacts = [], []
        for state in states:
            logits = net.logits(state[owner, col])
            lps = logits.log_softmax(-1).gather(1, y[:, None])[:, 0]
            misses = (logits.argmax(-1) != y).long()
            sums.append(torch.zeros(len(batch)).index_add_(0, owner, lps))
            exacts.append(torch.zeros(len(batch), dtype=torch.long).index_add_(0, owner, misses) == 0)
        sums = torch.stack(sums, 1).tolist()
        exacts = torch.stack(exacts, 1).tolist()
        for j, (i, label, _, target) in enumerate(batch):
            r = results[i]
            r.setdefault('logp', {})[label] = sums[j]
            if r['suite'] == 'contrast' and r['task'] in EXTRACTIVE:
                hits = r.setdefault('extractive', [False] * len(exacts[j]))
                r['extractive'] = [a or b for a, b in zip(hits, exacts[j])]
            if label == r['answer']:
                r.update(greedy_exact=exacts[j], answer_tokens=len(target))
    for r in results:
        if 'choices' in r:
            r['forced'] = strict_choice(r['logp'], r['answer'])
    return results


def strict_choice(scores, gold):
    others = [v for k, v in scores.items() if k != gold]
    return [s > max(v[i] for v in others) for i, s in enumerate(scores[gold])]


@torch.inference_mode()
def complete(net, tok, rows, max_new=MAX_NEW):
    """Independent final-exit free responses with no candidate or target text."""
    pending = [(r, [BOS] + tok.encode(r['prompt']).ids, []) for r in rows if r['generate']]
    for _ in range(max_new):
        pending.sort(key=lambda t: len(t[1]))
        next_round = []
        for k in range(0, len(pending), 32):
            chunk = pending[k:k+32]
            seq = [torch.tensor(t[1]) for t in chunk]
            x = pad_sequence(seq, batch_first=True, padding_value=PAD)
            states, _ = net.encode(x)
            last = states[-1][torch.arange(len(seq)), [len(s) - 1 for s in seq]]
            for (r, ids, output), token in zip(chunk, net.logits(last).argmax(-1).tolist()):
                output.append(token)
                ids.append(token)
                if token == EOS or len(output) == max_new or len(ids) > 128:
                    r.update(completion=tok.decode(output[:-1] if token == EOS else output,
                                                   skip_special_tokens=False),
                             generated_ids=output, ended=token == EOS)
                else:
                    next_round.append((r, ids, output))
        if not next_round:
            break
        pending = next_round


def summarize(rows):
    """Rates by layer (first to last). Group scores require all answers."""
    buckets = defaultdict(list)
    for row in rows:
        if row['answer'] is not None:
            buckets[row['suite'] + '/' + row['task']].append(row)
            if row['suite'] == 'diagnostic':
                buckets['diagnostic/all'].append(row)

    def rates(values):
        return [sum(col)/len(col) for col in zip(*values)]

    out = {}
    for key, batch in buckets.items():
        metrics = dict(n=len(batch), greedy_exact=rates([r['greedy_exact'] for r in batch]))
        if 'forced' in batch[0]:
            groups = defaultdict(list)
            for row in batch:
                groups[row['group']].append(row['forced'])
            strict = [[all(col) for col in zip(*items)] for items in groups.values()]
            metrics.update(groups=len(groups), choices=len(batch[0]['choices']),
                           forced=rates([r['forced'] for r in batch]), all_correct=rates(strict))
            if 'extractive' in batch[0]:
                metrics['extractive'] = rates([r['extractive'] for r in batch])
                metrics['wrong_extraction'] = rates([
                    [a and not b for a, b in zip(r['extractive'], r['greedy_exact'])]
                    for r in batch])
        if key == 'ordinary/eng_article':
            metrics['majority_rate'] = max(sum(row['answer'] == v for row in batch)
                                           for v in ('a','an')) / len(batch)
        out[key] = metrics
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                   encoding='utf8')
    tmp.replace(path)


def refresh(tag='growing64'):
    if Path(tag).name != tag or tag in ('', '.', '..'):
        raise ValueError('Supply the run directory name')
    torch.set_num_threads(1)
    root = RUNS / tag
    checks = sorted(root.glob('*_s[1-4].pt'), key=lambda p: (p.stem[-1], p.stem))
    if not checks:
        raise FileNotFoundError(f'No progressive checkpoints under {root}')
    output = RUNS / 'exams' / tag
    output.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows = scenarios()
    jobs = prepare(tok, rows)
    files = [Path(__file__), Path(__file__).with_name('network.py'),
             Path(__file__).with_name('progression.py'), TOKENIZER, DIAGNOSTICS, *VALIDATION]
    inputs = {p.name: sha(p) for p in files}
    inputs['cases'] = hashlib.sha256(json.dumps([rows, jobs], sort_keys=True).encode()).hexdigest()
    summary = dict(inputs=inputs, checkpoints={}, notes=[
        'Development only. All checkpoints get the same prompts, including future lessons.',
        'Rates run from layer 1 to the final layer using the shared readout.',
        'Forced choice maximizes summed answer log probability including punctuation and EOS. Ties fail.',
        'All_correct requires every group member. Greedy_exact requires all token argmaxes including EOS.',
        'Extractive means the free answer exactly matches either option in the passage. Wrong_extraction is the fraction of all rows matching the distractor.',
        'Ordinary object_kind includes an explicit definition. Question_only removes its context.',
        'Diagnostics have 126 short answers and 3 unscored writing prompts. All receive a short free decode.',
        'Raw files also include one empty and two seeded story completions. Free decoding stops at EOS or 16 tokens.',
    ])
    for path in checks:
        start = time.monotonic()
        dest = output / (path.stem + '.json')
        signature = sha(path)
        report = json.loads(dest.read_text()) if dest.exists() else {}
        if report.get('checkpoint_sha256') == signature and report.get('inputs') == inputs:
            print(path.stem, 'cached', flush=True)
        else:
            cp = torch.load(path, map_location='cpu', weights_only=True)
            net = ProgressiveLM(cp['kind'], cp['width'], cp['depth'])
            net.load_state_dict(cp['weights'])
            net.eval()
            results = score(net, rows, jobs)
            complete(net, tok, results)
            report = dict(inputs=inputs, checkpoint_sha256=signature,
                          model={k: cp[k] for k in ('kind','width','depth','stage','seed')},
                          seconds=round(time.monotonic()-start, 3),
                          summary=summarize(results), rows=results)
            write(dest, report)
            print(path.stem, report['seconds'], 's', flush=True)
        summary['checkpoints'][path.stem] = {k: v for k, v in report.items() if k not in ('rows','inputs')}
    write(output / 'summary.json', summary)
    print(output / 'summary.json')


if __name__ == '__main__':
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='growing64')
    refresh(parser.parse_args().tag)
