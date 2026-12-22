"""Read-only speaker diagnostic. Reuse fixed name assignments and unrestricted greedy decoding."""
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median

import torch
from tokenizers import Tokenizer

from . import phase15_names as names, phase15_score as scoring

t, OUT = names.t, names.OUT
LABELS = ('correct', 'alternative', 'outside_familiar', 'other')


def inventory(sets, tok):
    pools = {key: sorted({a.strip(' .') for g in groups for a in g['answers']})
             for key, (groups, _) in sets.items()}
    all_names = set().union(*pools.values())
    if len(all_names) != sum(map(len, pools.values())):
        raise ValueError('Overlapping name pools')
    counts, docs, qa_counts, speaker = (Counter() for _ in range(4))
    regex = re.compile(r'\b(?:'+'|'.join(sorted(all_names))+r')\b')
    prose = 0
    with (t.DATA/'train_1.jsonl').open() as stream:
        for r in map(json.loads, stream):
            if r['split'] != 'train':
                raise ValueError('Unexpected training partition')
            if r['source'] in scoring.old.PROSE:
                prose += 1
                matched = regex.findall(r['text'])
                counts.update(matched)
                docs.update(set(matched))
            if r['mode'] == 'qa':
                value = r['answer'].strip(' .')
                qa_counts[value] += 1
                if r['task'] == 'speaker':
                    speaker[value] += 1
    if sorted(speaker) != pools['familiar'] or prose != 42068:
        raise ValueError('Unexpected training inventory')
    result = {}
    for key, pool in pools.items():
        stats = [dict(name=w, pieces=len(tok.encode(' '+w).ids), prose=counts[w],
                      documents=docs[w], speaker_answers=speaker[w], all_qa_answers=qa_counts[w])
                 for w in pool]
        result[key] = dict(size=len(pool), names=stats, lengths=dict(Counter(r['pieces'] for r in stats)),
                           occurrences=sum(counts[w] for w in pool), median=median(counts[w] for w in pool),
                           minimum=min(counts[w] for w in pool), maximum=max(counts[w] for w in pool),
                           speaker_answers=sum(speaker[w] for w in pool), qa_answers=sum(qa_counts[w] for w in pool))
    return result


def classify(sequence, gold, alternate, familiar):
    if sequence == gold:
        return 'correct'
    if sequence == alternate:
        return 'alternative'
    return 'outside_familiar' if sequence in familiar else 'other'


def top(sequences, tok, n=5):
    finished = [tuple(seq) for seq in sequences if seq[-1] == names.qa.EOS]
    return dict(n=len(sequences), complete=len(finished), distinct=len(set(finished)),
                top=[dict(text=tok.decode(list(seq[:-1]), skip_special_tokens=False), ids=list(seq), count=count)
                     for seq, count in Counter(finished).most_common(n)])


def measure(net, prepared, familiar, tok, reference):
    groups, jobs = prepared
    prefixes = [jobs[6*j+2*i][0] for j in range(len(groups)) for i in (0, 1)]
    generated = scoring.decode(net, prefixes)
    counts, detail, whole = Counter(), [], 0
    for j, row in enumerate(groups):
        if len(row['answers']) != 2:
            raise ValueError('Expected a pair')
        flags = []
        for i in (0, 1):
            seq = tuple(generated[2*j+i])
            target, alt = (tuple(jobs[6*j+2*i+k][1]) for k in (i, 1-i))
            label = classify(seq, target, alt, familiar)
            counts[label] += 1
            flags.append(label == 'correct')
            detail.append(dict(id=row['ids'][i], family=row['family'], target=row['answers'][i],
                               alternate=row['answers'][1-i], ids=list(seq), category=label))
        whole += int(all(flags))
    if (counts['correct'], whole, len(prefixes)) != (reference['exact_hits'], reference['whole_exact_hits'], reference['n']):
        raise ValueError('Name replay disagrees with archived scoring')
    return dict(**{k:counts[k] for k in LABELS}, whole=whole, groups=len(groups), rows=detail,
                **top(generated, tok))


@torch.inference_mode()
def run():
    t.specification('relu_signed', 101)
    _, (families, jobs) = scoring.old.prior.prepared_v2()
    sets = names.build()
    tok = Tokenizer.from_file(str(t.DATA/'tokenizer.json'))
    pools = inventory(sets, tok)
    familiar = {tuple(tok.encode(' '+row['name']+'.').ids + [names.qa.EOS])
                for row in pools['familiar']['names']}
    prefixes = []
    at = 0
    for family in families:
        n = len(family['ids'])
        prefixes.extend(jobs[at+i*n][0] for i in range(n))
        at += n*(n+1)
    records = {}
    files = [Path(__file__), Path(names.__file__), Path(scoring.__file__), t.DATA/'train_1.jsonl']
    for arm in names.ARMS:
        net, rec = scoring.checkpoint(arm)
        archived = OUT/f'names_{arm}.json'
        saved, all_qa = (json.loads(p.read_text()) for p in (archived, scoring.destination(arm)))
        if (rec['sha256'] != saved['sha256'] or saved['sha256'] != all_qa['sha256']
                or saved['code'] != t.digest(Path(names.__file__)) or all_qa['audit_sources'] != scoring.provenance()):
            raise ValueError('Stale reference')
        files.extend([archived, scoring.destination(arm)])
        results = {k:measure(net, prepared, familiar, tok, saved['results'][k])
                   for k, prepared in sets.items()}
        generated = scoring.decode(net, prefixes)
        original = {uid:ids for g in all_qa['v2']['groups'] for uid, ids in zip(g['ids'],g['generated_ids'], strict=True)}
        if (len(generated) != 636 or generated != list(original.values()) or
                any(row['ids'] != original[row['id']] for row in results['original']['rows'])):
            raise ValueError('Full validation greedy replay mismatch')
        records[arm] = dict(checkpoint=rec['sha256'], sets=results, overall=top(generated,tok))
        print(arm, [(k, [v[c] for c in LABELS]) for k,v in results.items()], flush=True)
    return dict(inputs={p.name:t.digest(p) for p in files}, pools=pools, records=records)


def markdown(doc):
    lines = ['# What did the speaker models actually generate?', '',
             'All three frozen seed-101 models replayed the [name substitutions](NAMES.md). '
             'Every pool reproduced the exact-answer and whole-family counts. Original responses '
             'also matched the saved generated tokens. The synthetic substitutions reuse 24 '
             'underlying validation families.', '', '## Wave-one name exposure', '',
             'Each length counts tokens in a name with a leading space, excluding punctuation. '
             'Prose counts case-sensitive whole-word mentions in 42,068 training stories, dialogues '
             'and creative texts. Answer counts require an entire name as the answer.', '',
             '| Pool | Names | Length × names | Speaker answers | All QA answers | Prose mentions | Median per name | Range |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for key, p in doc['pools'].items():
        lengths = ', '.join(f'{k} × {v}' for k,v in sorted(p['lengths'].items()))
        lines.append(f"| {key} | {p['size']} | {lengths} | {p['speaker_answers']:,} | {p['qa_answers']:,} | "
                     f"{p['occurrences']:,} | {p['median']:g} | {p['minimum']}–{p['maximum']} |")
    lines += ['', '## Exact output categories', '',
              'Alternative means the other person in the story. Outside familiar means a training '
              'speaker name absent from the pair. Other includes malformed or unfinished responses. '
              'Matching uses the entire token sequence through punctuation and the end marker. '
              'Generation stops after 16 tokens. The four columns partition all prompts.', '',
              '| Model | Pool | Prompts | Correct | Alternative | Outside familiar | Other | Complete families |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm, record in doc['records'].items():
        for key, p in record['sets'].items():
            lines.append(f"| {arm} | {key} | {p['n']} | {p['correct']} | {p['alternative']} | "
                         f"{p['outside_familiar']} | {p['other']} | {p['whole']}/{p['groups']} |")
    lines += ['', '## Most frequent complete answers on all 636 v2 questions', '',
              'A fresh unrestricted decode matched every archived output token. Frequencies exclude '
              'unfinished answers. Reuse across different questions can reflect shared valid answers.', '',
              '| Model | Finished | Distinct | Five most frequent answers and counts |',
              '|---|---:|---:|---|']
    for arm, record in doc['records'].items():
        p = record['overall']
        frequent = ', '.join(f"“{r['text'].strip()}” ({r['count']})" for r in p['top'])
        lines.append(f"| {arm} | {p['complete']} | {p['distinct']} | {frequent} |")
    lines += ['', 'Name exposure, tokenization and context differ together. The two single-token pools '
              'help separate segmentation from familiarity, but this comparison cannot isolate why the '
              'models favor particular names. See the [question-change check](SPEAKER.md) for role transfer.',
              '', '[Per-name and per-prompt results](outputs.json) · [Code](../../../phase15_name_outputs.py)', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    doc = run()
    t.p.write_json(OUT/'outputs.json', doc)
    (OUT/'OUTPUTS.md').write_text(markdown(doc))
