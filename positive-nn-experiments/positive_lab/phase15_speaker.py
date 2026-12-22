"""Stress-test what 191/192 familiar-name successes mean. Change only the requested food."""
from collections import Counter
import json
from pathlib import Path
import re
import time

from tokenizers import Tokenizer
import torch
from . import phase15_names as names

t,qa,OUT=names.t,names.qa,names.OUT


def cases():
    tok=Tokenizer.from_file(str(t.DATA/'tokenizer.json'))
    with (t.DATA/'train_1.jsonl').open() as stream:
        records=[r for r in map(json.loads,stream) if r.get('task')=='speaker']
    def get_food(line):
        return line.split('?')[0].split()[-1]
    if not all(get_food(r['prompt'].split('\nQ: ')[1])==r['facts']['x'] for r in records):
        raise ValueError('Unexpected training role')
    known={r['text'] for r in records}
    original={r['id']:r for i in range(1,5) for r in map(json.loads,(t.DATA/f'val_{i}.jsonl').open())
              if r.get('task')=='speaker'}
    sets=names.build()
    probes={}
    for label,(groups,jobs) in sets.items():
        batch=[]
        at=0
        base_ids=set()
        for group in groups:
            for i,uid in enumerate(group['ids']):
                row=original[uid[:28]] if uid[:28] in original else original[uid]
                base=row['prompt'].split('\nQ:')[0]
                f=row['facts']
                if not re.search(r'"I (?:would like|want|will have) '+f['y']+r'\."',base):
                    continue
                base_ids.add(row['family'])
                prefix=tok.decode(jobs[at+2*i][0][1:]).split('\nQ:')[0]
                if f['x']==f['y'] or any(prefix.count(w)!=1 for w in (f['x'],f['y'])):
                    raise ValueError('Ambiguous food')
                for j,w in enumerate((f['x'],f['y'])):
                    question=prefix+'\nQ: Who wanted '+w+'?\nA:'
                    for a in (i,1-i):
                        answer=group['answers'][a]
                        if question+answer in known:
                            raise ValueError('Training overlap')
                        x=[2]+tok.encode(question).ids
                        y=tok.encode(answer).ids+[3]
                        if x[1:]+y[:-1]!=tok.encode(question+answer).ids or len(x)+len(y)>129:
                            raise ValueError('Boundary error')
                        batch.append((x,y))
            at+=6
        probes[label]=(len(base_ids),batch)
    return len(records),probes


def aggregate(result):
    # Each story has two questions. For each, candidates are requester and declarative speaker.
    if len(result)%4:
        raise ValueError('Incomplete story')
    counts=Counter()
    for start in range(0,len(result),4):
        a,b,c,d=result[start:start+4]
        counts['stories']+=1
        counts['request']+=a[1]
        counts['declaration']+=d[1]
        counts['both']+=a[1] and d[1]
        counts['repeat_request']+=a[1] and c[1]
        counts['choice_both']+=a[0]>b[0] and d[0]>c[0]
    return dict(counts)


def report(n,all_rows):
    lines=['# Does the model use the food in the question?', '',
           f'All {n:,} speaker training prompts ask about the food in a request. The speaker who declares a preference is never the correct answer on this task. The wording alone could identify the target role without matching the requested food.', '',
           'For a follow-up on the [name experiment](NAMES.md), keep the paragraph fixed. Ask “Who wanted …?” once about the requested food and once about the other food. In the second sentence type we restrict the speaker to “I want”, “I will have” or “I would like”. Each case has two distinct foods and two distinct people. The second question tests a role absent from training. This is an exploratory distribution shift.', '',
           '| Model | Names | Stories | Request correct | Other correct | Both correct | Requester repeated | Both preferred |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm,row in all_rows.items():
        for label,d in row['results'].items():
            lines.append(f"| {arm} | {label} | {d['stories']} | {d['request']} | {d['declaration']} | {d['both']} | {d['repeat_request']} | {d['choice_both']} |")
    lines+=['', 'Stories include both name assignments. The familiar and other pools repeat each underlying story with eight mappings. Both preferred uses candidate likelihoods. Other columns require greedy exact generation through EOS. Requester repeated means the model gave the requester’s name for both foods.', '',
            '[Counts](speaker.json) · [Code](../../../phase15_speaker.py)', '']
    (OUT/'SPEAKER.md').write_text('\n'.join(lines))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    n,probes=cases()
    all_rows={}
    for arm in names.ARMS:
        if arm!='baseline':
            for _ in range(200):
                if names.train.path(arm).with_suffix('.json').exists():
                    break
                time.sleep(5)
        net,record=t.load('relu_signed',101) if arm=='baseline' else names.train.load(arm)
        rows={k:aggregate(qa.predictions(net,jobs)) for k,(_,jobs) in probes.items()}
        print(arm,rows,flush=True)
        all_rows[arm]=dict(sha256=record['sha256'],results=rows)
        t.p.write_json(OUT/'speaker.json',dict(records=n,rows=all_rows,code=t.digest(Path(__file__))))
    report(n,all_rows)
