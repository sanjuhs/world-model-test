"""Exploratory validation replay. Does ranking change when the answer words stay in order?"""
from collections import Counter
import json
import re
from pathlib import Path

from . import phase1_qa_errors as qa


def later_word(passage, answers):
    if len(answers) != 2:
        return None
    matches = [re.fullmatch(r' (?:The )?([A-Za-z]+)\.', a) for a in answers]
    if not all(matches):
        return None
    words = re.findall(r"[a-z]+", passage.lower())
    a, b = [m.group(1).lower() for m in matches]
    if a == b or words.count(a) != 1 or words.count(b) != 1:
        return None
    return int(words.index(a) < words.index(b))


def count(groups, cases):
    counts = Counter()
    for g in groups:
        picks = g['choice']
        counts['families'] += 1
        counts['constant'] += len(set(picks)) == 1
        last = cases.get(g['family'])
        if last is None:
            continue
        counts['eligible'] += 1
        for key in ('choice','greedy'):
            pred=g[key]
            label=('last' if pred==[last,last] else 'first' if pred==[1-last,1-last]
                   else 'correct' if pred==[0,1] else 'reversed' if pred==[1,0] else 'unmatched')
            counts[key+'_'+label] += 1
    return counts


def verify():
    meta,(families,_)=qa.inputs()
    passages={}
    for i in range(1,5):
        with (qa.train.DATA/f'val_{i}.jsonl').open() as f:
            for r in map(json.loads,f):
                if r['source'] in qa.qa.SOURCES:
                    passages[r['id']]=r['prompt'].split('\nQ: ',1)[0]
    cases={}
    for g in families:
        if len(g['answers'])==2:
            i,j=[later_word(passages[k],g['answers']) for k in g['ids']]
            if i is not None and i==j:
                cases[g['family']]=i
    if len(cases)!=200 or len({g['family'] for g in families})!=len(families):
        raise ValueError('Unexpected eligible validation set')
    rows=[]
    pooled=Counter()
    for kind in qa.train.KINDS:
        for seed in qa.train.SEEDS:
            record=json.loads((qa.OUT/f'v2_{kind}_{seed}.json').read_text())
            if (meta!=record['inputs'] or record['spec']['sha256']!=qa.train.digest(qa.train.path(kind,seed))
                or any(r[k]!=g[k] for r,g in zip(record['groups'],families,strict=True)
                       for k in ('ids','source','family','answers'))):
                raise ValueError('Mismatch with validation families or checkpoint')
            c=count(record['groups'],cases)
            if c['choice_unmatched'] or c['eligible']!=len(cases):
                raise ValueError('Incomplete choice rankings')
            rows.append(dict(kind=kind,seed=seed,counts=c))
            pooled.update(c)
    return dict(rows=rows,total=pooled,later_answer_index=cases)


def report(data):
    t=data['total']
    lines=['# Do candidate rankings change when the answer changes?', '',
           'This exploratory check reuses the nine frozen v2 validation predictions. The two or four candidate answers are the same within each family. We rank complete suffixes including the end marker under each passage. The question stays fixed. Scores are pooled over three models and three seeds on the same 306 families.', '',
           f"The same candidate ranked first for every version in {t['constant']:,} of {t['families']:,} family evaluations ({t['constant']/t['families']:.1%}).", '',
           '## When both answer words appear in the same order', '',
           'Keep a pair when both answers are single alphabetic words after removing the optional leading “The” and the period. Each word must appear exactly once in each passage, with the same relative order in both. Match case-insensitive alphabetic words before the question. This selects 200 of 306 families.', '',
           'First and last count the same candidate preferred on both versions by its position among the two mentions. Correct and reversed require a different preference on each version. The final column counts both answers correct in unconstrained greedy generation.', '',
           '| Model | Seed | Constant /306 | First /200 | Last /200 | Correct /200 | Reversed /200 | Generated /200 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in data['rows']+[dict(kind='Pooled',seed='All',counts=t)]:
        c=r['counts']
        nums=[c.get(k,0) for k in ('constant','choice_first','choice_last','choice_correct','choice_reversed','greedy_correct')]
        lines.append('| '+' | '.join(map(str,[r['kind'],r['seed'],*nums]))+' |')
    lines+=['', 'The pooled row uses 2,754 family evaluations and 1,800 eligible pair evaluations. It cannot identify the cause of stable rankings. An unchanged winner can hide some movement in log probability. This analysis was added after inspecting the results and has no role in deciding whether to scale.', '',
            '[Counts and eligible family IDs](mentions.json) · [Analysis code](../../../phase1_mentions.py)', '']
    return '\n'.join(lines)


if __name__=='__main__':
    data=verify()
    qa.write_json(qa.OUT/'mentions.json',data)
    (qa.OUT/'MENTIONS.md').write_text(report(data))
    print(report(data))
