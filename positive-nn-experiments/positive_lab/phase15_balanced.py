"""Small matched-depth, ordinary language modeling diagnostic on a balanced speaker task."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from . import phase1_train as t
from .phase15_names import OTHER
from .phase2_qa import predictions

OUT=t.p.RUNS/'phase15'/'balanced'
PROTOCOL=OUT/'PROTOCOL.md'
SEED=101
STEPS=3000
BS=18


def pools(tok):
    with (t.DATA/'train_1.jsonl').open() as f:
        src=[r for r in map(json.loads,f) if r.get('task')=='speaker']
    familiar=sorted({r['answer'].strip(' .') for r in src}|{'Alex','John','Tim','Dan','Lily'})
    foods=sorted({r['facts'][k] for r in src for k in ('x','y')})
    if (len(familiar),len(OTHER),len(foods))!=(40,16,20) or set(familiar)&set(OTHER):
        raise ValueError('Name pool mismatch')
    if any(len(tok.encode(' '+w).ids)!=1 for w in familiar+OTHER+foods):
        raise ValueError('Expected one token per item')
    return familiar,OTHER,foods


def examples(pair,food,order):
    a,b=pair
    x,y=food
    for first,second in [(a,b),(b,a)]:
        clauses=[f'{first} asked for {x}.',f'{second} wanted {y}.']
        if order:
            clauses.reverse()
        story='At lunch, '+' '.join(clauses)
        for item,answer,other in [(x,first,second),(y,second,first)]:
            yield story+f'\nQ: Who wanted {item}?\nA:',answer,other


def stream():
    tok=Tokenizer.from_file(str(t.DATA/'tokenizer.json'))
    familiar,other,foods=pools(tok)
    rng=random.Random(510112)
    combos=list(combinations(foods,2))
    rng.shuffle(combos)
    fitfoods,held=combos[40:],combos[:40]
    def make(names,foodset,n):
        seen=set()
        while len(seen)<n:
            pair=tuple(sorted(rng.sample(names,2)))
            food=rng.choice(foodset)
            item=(pair,food)
            if item in seen:
                continue
            seen.add(item)
            if rng.randrange(2):
                food=food[::-1]
            yield pair,food,rng.randrange(2)
    records=[]
    for triple in make(familiar,fitfoods,12000):
        records.extend(p+' '+a+'.' for p,a,_ in examples(*triple))
    if len(set(records))!=48000:
        raise ValueError('Duplicate QA')
    # All names occur in prose. No neutral line asks a question or lists food.
    names=familiar+other
    for j in range(6000):
        a,b=rng.sample(names,2)
        records.append(f'One day, {a} and {b} went to the park.')
    rng.shuffle(records)
    ids=[enc.ids+[3] for enc in tok.encode_batch(records)]
    if len(ids)!=STEPS*BS or max(map(len,ids))>128:
        raise ValueError('Budget mismatch')
    batches=[]
    counts=torch.zeros(4096,dtype=torch.long)
    for i in range(0,len(ids),BS):
        chunk=ids[i:i+BS]
        y=torch.full((BS,max(map(len,chunk))),-100,dtype=torch.long)
        for r,seq in enumerate(chunk):
            y[r,:len(seq)]=torch.tensor(seq)
        x=F.pad(y[:,:-1],(1,0),value=2).clamp_min(0)
        counts+=torch.bincount(y[y!=-100],minlength=4096)
        batches.append((x,y))
    for w in other:
        if counts[tok.encode(' '+w).ids[0]]<=0:
            raise ValueError('Unexposed name')
    probes={'familiar':[],'new_labels':[]}
    used=set()
    seen=set(records)
    for pair,food,order in make(familiar,held,600):
        while True:
            second=tuple(sorted(rng.sample(other,2)))
            key=(second,tuple(sorted(food)))
            if key not in used:
                used.add(key)
                break
        for label,persons in [('familiar',pair),('new_labels',second)]:
            for prompt,correct,alt in examples(persons,food,order):
                for ans in [correct,alt]:
                    s=prompt+' '+ans+'.'
                    x=[2]+tok.encode(prompt).ids
                    y=tok.encode(' '+ans+'.').ids+[3]
                    if s in seen or len(y)!=3 or x[1:]+y[:-1]!=tok.encode(s).ids:
                        raise ValueError('Unexpected question encoding or overlap')
                    probes[label].append((x,y))
    if any(len(x)!=len(y) for (x,_),(y,_) in zip(*probes.values(),strict=True)):
        raise ValueError('Token length shift')
    metadata=dict(training_digest=sha256(json.dumps(ids).encode()).hexdigest(),
                  probe_digest=sha256(json.dumps(probes).encode()).hexdigest(),
                  targets=int(counts.sum()),familiar=familiar,other=other,foods=foods,
                  held_pairs=[list(f) for f in held],tokenizer=t.digest(t.DATA/'tokenizer.json'))
    return batches,counts,probes,metadata


def initialize(depth,counts):
    if depth not in (2,8):
        raise ValueError(depth)
    net=t.model('relu_signed',SEED)
    net.layers=net.layers[:depth]
    with torch.no_grad():
        net.bias.copy_(counts.double().log1p().float())
    return net


def scores(values):
    if len(values)!=4800:
        raise ValueError('Missing prompts')
    total=Counter()
    for start in range(0,len(values),8):
        v=values[start:start+8]
        correct=[hit for _,hit in v[::2]]
        picks=[v[j][0]>v[j+1][0] for j in range(0,8,2)]
        total.update(dict(exact=sum(correct),whole=all(correct),choice=sum(picks),preferred=all(picks),
                          requester=sum(correct[::2]),declarative=sum(correct[1::2]),
                          both_questions=sum(correct[i] and correct[i+1] for i in (0,2)),
                          groups=1))
    return dict(total)


def fit(depth):
    dest=OUT/f'depth_{depth}.pt'
    batches,counts,probes,metadata=stream()
    net=initialize(depth,counts)
    identity=dict(depth=depth,seed=SEED,initial=t.fingerprint(net),shared=t.fingerprint(initialize(2,counts)),
                  parameters=sum(p.numel() for p in net.parameters()),data=metadata,
                  code={p.name:t.digest(p) for p in [PROTOCOL,Path(__file__),Path(t.__file__),
                            t.p.ROOT/'phase0_model.py',t.p.ROOT/'phase2_qa.py',t.p.ROOT/'phase15_names.py']})
    if dest.exists():
        saved=torch.load(dest,weights_only=True,map_location='cpu')
        if saved['identity']!=identity:
            raise ValueError('Provenance changed')
        net.load_state_dict(saved['weights'])
        history=saved['history']
    else:
        print(depth,'layers',metadata['targets'],'targets',identity['parameters'],'parameters',flush=True)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,betas=(.9,.95),weight_decay=.01,foreach=True)
        start=time.monotonic()
        history=[]
        for step,(x,y) in enumerate(batches,1):
            lr=.003*min(1.,step/200)*(.55+.45*math.cos(math.pi*step/STEPS))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            valid=y!=-100
            ce=F.cross_entropy(net.logits(net.encode(x)[0][-1][valid]),y[valid])
            ce.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            net.constrain()
            if step==1 or step%250==0:
                history.append(dict(step=step,lr=lr,ce=ce.item(),norm=grad.item(),seconds=time.monotonic()-start))
                print(depth,step,round(ce.item(),4),round(history[-1]['seconds'],1),flush=True)
        t.base.validate(net)
        t.base.save(dest,dict(identity=identity,weights=net.state_dict(),history=history))
    if history[-1]['step']!=STEPS:
        raise ValueError('Incomplete fit')
    net.eval()
    results={k:scores(predictions(net,jobs)) for k,jobs in probes.items()}
    record=dict(identity=identity,sha256=t.digest(dest),results=results,history=history)
    path=dest.with_suffix('.json')
    if path.exists() and json.loads(path.read_text())!=record:
        raise ValueError('Replay mismatch')
    t.p.write_json(path,record)
    print(results,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('depth',type=int,choices=(2,8))
    depth=cli.parse_args().depth
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/f'depth_{depth}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(depth)
