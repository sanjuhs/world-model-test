"""Controlled compositional stress test after scope.py. No training or tuning."""
from pathlib import Path
import json
import random
from statistics import median

import torch
from . import scope as s
from .progression import write_json

OUT=s.RUNS/'action'


def pair(assignments,rng):
    names,nouns=zip(*assignments)
    assert len(set(names))==len(set(nouns))==4
    actors=rng.sample(names,2)
    grid=[(who,verb) for who in actors for verb in ('held','lifted')]
    perm=rng.sample(range(4),4)
    action=[grid[j][1] for j in perm]
    repeated=[grid[j][0] for j in perm]
    def rows(who):
        clauses=[f'{a} {b} the {c} .' for a,b,c in zip(who,action,nouns)]
        out=[]
        for version in (clauses,clauses[::-1]):
            for j in range(4):
                i=perm.index(j)
                prompt=' '.join(version)+f' item {action[i]} by {who[i]}'
                out.append((s.d.encode(prompt),s.d.INDEX[nouns[i]]))
        return out
    return rows(names),rows(repeated)


def prepare(raw):
    assert len(raw)==450*8
    rng=random.Random(8821)
    control,challenge=[],[]
    seen=set()
    for i in range(0,len(raw),8):
        assignments=[(s.d.VOCAB[x[-1]],s.d.VOCAB[y]) for x,y in raw[i:i+4]]
        a,b=pair(assignments,rng)
        for j in (0,2,4,6):
            x,y=b[j]
            other,z=b[j+1]
            assert len(x)==len(other)==24 and x[-1]==other[-1] and y!=z
            assert x[:-3]==other[:-3] and x[-2:]==other[-2:] and x[-3]!=other[-3]
        assert [y for _,y in a]==[y for _,y in b]
        assert len(set(x[-1] for x,_ in b))==2 and len(set(x[-1] for x,_ in a))==4
        # Count exact repeated challenge scenes, if any.
        seen.add(b[0][0][:20])
        control+=a
        challenge+=b
    return dict(control=control,challenge=challenge),len(seen)


def evaluate(net,batches):
    result,preds,hits=s.assess(net,batches,4)
    pairs=preds.reshape(-1,2)
    counts=dict(changes=int((pairs[:,0]!=pairs[:,1]).sum()),both_correct=int(hits.reshape(-1,2).all(1).sum()),
                pairs=len(pairs))
    return result,counts,[s.d.VOCAB[y] for y in preds[:4]]


def render(data):
    lines=['# Is the verb part of the lookup?', '',
       'All 40 trained models are frozen. Each scene has four items. The control gives four people one item each. The challenge gives two people two items each, one held and one lifted. Answering all eight questions requires matching both the person and action in both story orders.', '',
       'Each rate is the median of five seeds. Individual accuracy uses 3,600 questions. Whole-scene accuracy uses 450 scenes. Switch and Both use the 1,800 pairs of challenge prompts that differ only in the question verb. A verb-blind model cannot exceed 50% individual accuracy or solve a whole challenge scene.', '',
       '| Model | Control individual | Control scenes | Challenge individual | Challenge scenes | Switch | Both correct |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for arm in s.ARMS:
        group=[r for r in data['records'] if r['arm']==arm]
        ratios=[]
        for field,key,denom in [('control','correct','prompts'),('control','scenes','n_scenes'),
            ('challenge','correct','prompts'),('challenge','scenes','n_scenes'),
            ('pairs','changes','pairs'),('pairs','both_correct','pairs')]:
            ratios.append(f'{100*median(r[field][key]/r[field][denom] for r in group):.2f}%')
        lines.append('| '+' | '.join([arm,*ratios])+' |')
    c=[r for r in data['records'] if r['arm']=='positive_sentence']
    lines+=['', 'For the nonnegative sentence memory, complete challenge scenes out of 450 in seed order were '+', '.join(str(r['challenge']['scenes']) for r in c)+'.',
         '', '## First scene in file order', '', '> '+data['story'], '',
         '| Question | Correct answer | Nonnegative sentence model, seed 331 |','|---|---|---|']
    for q,pred in zip(data['example'],c[0]['example']):
        lines.append('| '+' | '.join([q['question'],q['gold'],pred])+' |')
    lines+=['', f"There were {data['unique_stories']} distinct ordered challenge stories. The test reuses the four-object sets from the earlier benchmark. Training had one object per person, two or three people and no action-specific question. This test asks how well that learned rule transfers without any further instruction. A failure here cannot settle whether action training would help.",'',
       '[Pre-scoring plan](../../ACTION.md) · [Code](../../action.py) · [All seeds](results.json)','']
    (OUT/'README.md').write_text('\n'.join(lines))


def main():
    torch.set_num_threads(1)
    source=s.sources()
    summary=s.OUT/'summary.json'
    cohort=json.loads(summary.read_text())
    assert cohort['sources']==source and len(cohort['records'])==40
    assert not (OUT/'results.json').exists()
    rows=cohort['records']
    assert {(r['arm'],r['seed']) for r in rows}=={(arm,seed) for arm in s.ARMS for seed in s.SEEDS}
    saved=[s.load(r['arm'],r['seed'],source) for r in rows]
    assert all(rec['sha256']==r['sha256'] for (_,rec),r in zip(saved,rows))
    probes,unique=prepare(s.d.cases('test')['brief4'])
    inputs={c:list(s.prior.pack(rows,128)) for c,rows in probes.items()}
    examples=probes['challenge'][:4]
    result=dict(sources={p.name:s.digest(p) for p in (Path(__file__),s.ROOT/'ACTION.md',summary)},unique_stories=unique,
        story=s.d.decode(examples[0][0][:20]).replace(' .','.'),
        example=[dict(question=s.d.decode(x[-4:]),gold=s.d.VOCAB[y]) for x,y in examples],records=[])
    for net,rec in saved:
        control,_,_=evaluate(net,inputs['control'])
        challenge,pairs,example=evaluate(net,inputs['challenge'])
        result['records'].append(dict(arm=rec['arm'],seed=rec['seed'],sha256=rec['sha256'],control=control,
                                      challenge=challenge,pairs=pairs,example=example))
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/'results.json',result)
    render(result)


if __name__=='__main__':
    main()
