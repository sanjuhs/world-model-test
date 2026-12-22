"""Exploratory read-only speaker name substitutions on v2 validation stories."""
from collections import Counter, defaultdict
from itertools import combinations
import json
import random
import re
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from . import phase2_qa as qa, phase15_train as train

t=train.t
OUT=train.ROOT/'checks'
OTHER='Lucy Bob Mary Jill Jim Sue Sarah Sally Billy Jane Amy Jake Daisy Anna Sara Fred'.split()
ARMS=('baseline','answer','contrast')


def build():
    tok=Tokenizer.from_file(str(t.DATA/'tokenizer.json'))
    with (t.DATA/'train_1.jsonl').open() as f:
        training=[r for r in map(json.loads,f) if r['mode']=='qa']
    seen={r['text'] for r in training}
    def name(r):
        return r['answer'].strip(' .')
    familiar=sorted({name(r) for r in training if r['task']=='speaker'})
    if len(familiar)!=35 or set(OTHER)&{name(r) for r in training}:
        raise ValueError('Unmatched speaker labels')
    if any(len(tok.encode(' '+w).ids)!=1 for w in familiar+OTHER):
        raise ValueError('Not a single name token')
    val=defaultdict(list)
    for stage in range(1,5):
        with (t.DATA/f'val_{stage}.jsonl').open() as f:
            for r in map(json.loads,f):
                if r.get('task')=='speaker':
                    val[r['family']].append(r)
    original=[r for group in val.values() for r in group]
    original_names={name(r) for r in original}
    if (len(val),len(original),len(original_names))!=(24,48,10) or original_names&set(familiar+OTHER):
        raise ValueError('Unexpected held-out name set')
    if any(len(tok.encode(' '+w).ids)<2 for w in original_names):
        raise ValueError('Single-token held-out name')
    pools={'original':original}
    for label,names in [('other',OTHER),('familiar',familiar)]:
        options=list(combinations(names,2))
        random.Random(1501).shuffle(options)
        fresh=[]
        for family,group in sorted(val.items()):
            old=sorted(map(name,group))
            pattern=re.compile(r'\b('+'|'.join(old)+r')\b')
            for j in range(4):
                while options:
                    pair=options.pop()
                    variants=[]
                    for order,new in enumerate((pair,pair[::-1])):
                        change=dict(zip(old,new,strict=True))
                        for row in group:
                            tag=f'-{label}-{j}-{order}'
                            text={k:pattern.sub(lambda m:change[m[0]],row[k]) for k in ('text','prompt','answer')}
                            variants.append(dict(row,**text,id=row['id']+tag,family=family+tag))
                    if all(r['text'] not in seen for r in variants):
                        fresh.extend(variants)
                        break
                else:
                    raise ValueError('No fresh name pair')
        if len(fresh)!=384 or len({r['text'] for r in fresh})!=len(fresh):
            raise ValueError('Repeated variant')
        pools[label]=fresh
    return {label:qa.prepare(records,tok) for label,records in pools.items()}


@torch.inference_mode()
def measure(arm,sets):
    net,rec=t.load('relu_signed',101) if arm=='baseline' else train.load(arm)
    results={}
    for label,(groups,jobs) in sets.items():
        rows=qa.family_scores(groups,qa.predictions(net,jobs))
        results[label]=dict(qa.summarize(rows)['all'],reversed=sum(r['choice']==[1,0] for r in rows))
    t.p.write_json(OUT/f'names_{arm}.json',dict(code=t.digest(Path(__file__)),sha256=rec['sha256'],results=results))
    print(arm,[(k,r['whole_exact_hits'],r['whole_hits'],r['reversed']) for k,r in results.items()],flush=True)


def report():
    lines=['# Does the speaker name change the result?', '',
           'This exploratory check was motivated by the control model. Of its 2,705 exact training families, 2,592 were speaker questions. The 35 speaker names in wave one each use a single leading-space token. The ten validation speaker names each require two to four. The original 24 validation families stay in the gate unchanged.', '',
           'We hold the question and all other words fixed, consistently replacing the two names in the passage and expected answers. Each of 24 families receives four distinct name pairs, each mapped both ways. One pool uses names observed as speaker labels. The other pool uses 16 single-token names never used as exact wave-one QA answers. We reject exact training examples. Both new conditions reuse the same 24 underlying families. They are diagnostic variants, not independent validation families.', '',
           '| Model | Name pool | Questions correct | Whole families | Both preferred | Preference reversed |',
           '|---|---|---:|---:|---:|---:|']
    for arm in ARMS:
        data=json.loads((OUT/f'names_{arm}.json').read_text())
        scored=json.loads((train.ROOT/'scores'/f'{arm}.json').read_text())
        if (data['code']!=t.digest(Path(__file__)) or data['sha256']!=scored['sha256'] or
                data['results']['original']['whole_exact_hits']!=scored['qa']['task_speaker']['whole_exact_hits']):
            raise ValueError('Unmatched reference')
        for label,d in data['results'].items():
            lines.append(f"| {arm} | {label} | {d['exact_hits']}/{d['n']} | {d['whole_exact_hits']}/{d['groups']} | {d['whole_hits']}/{d['groups']} | {d['reversed']}/{d['groups']} |")
    lines+=['', 'Original means unchanged validation. Other means a single-token name absent from QA targets. Familiar means a training speaker name. A difference between the two single-token conditions implicates more than segmentation alone. Token frequency and contextual familiarity still differ. Speaker questions can also use the form of the request as a shortcut.', '',
            '[Code and name pools](../../../phase15_names.py) · [Baseline](names_baseline.json) · [Answer](names_answer.json) · [Contrast](names_contrast.json)', '']
    (OUT/'NAMES.md').write_text('\n'.join(lines))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sets=build()
    for arm in ARMS:
        if arm!='baseline':
            for _ in range(260):
                if train.path(arm).with_suffix('.json').exists():
                    break
                time.sleep(5)
        measure(arm,sets)
    for _ in range(100):
        if all((train.ROOT/'scores'/f'{arm}.json').is_file() for arm in ARMS):
            break
        time.sleep(5)
    report()
