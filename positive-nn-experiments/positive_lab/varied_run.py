"""Paired mixed vs uniform clause lengths. See VARIED.md for the frozen comparison."""
from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import random
import time
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F
from curriculum import varied_owners as data
from .network import Tiny, rms, unit, weight
from .progression import RUNS, ROOT, write_json

OUT=RUNS/'varied'
ARMS=('tied_B','tied_signed','B','C','A','signed','constant_B')
SEEDS=(257,269,281,293,307)
REGIMES=('uniform','mixed')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {p.name:digest(p) for p in (Path(__file__),Path(data.__file__),ROOT/'network.py',
                                     ROOT/'VARIED.md',ROOT.parent/'curriculum'/'binding.py')}


def build(arm,dim=48):
    assert arm in ARMS
    v=len(data.VOCAB)
    model=Tiny('C' if arm.startswith(('tied_','constant_')) else arm,v,data.MAX_LENGTH,dim)
    if arm in ('tied_B','constant_B'):
        model.kind='B'
        for layer in model.layers:
            layer.kind='B'
        if arm=='constant_B':
            model.layers[1].bias.requires_grad_(False)
    if arm=='tied_signed':
        model.kind='signed'
        model.embedding=torch.nn.Parameter(weight(dim,v,False).detach().T.contiguous())
        model.read=weight(dim,v,False)
        for layer in model.layers:
            layer.kind='signed'
            layer.positive=False
            layer.q=weight(dim,dim,False)
            layer.vo=weight(dim,2*dim,False)
            layer.up=weight(dim,dim*5,False)
    return model.eval()


def pack(rows,size=64):
    for i in range(0,len(rows),size):
        batch=rows[i:i+size]
        length=max(len(x) for x,_ in batch)
        ids=torch.tensor([list(x)+[0]*(length-len(x)) for x,_ in batch])
        yield ids,torch.tensor([len(x) for x,_ in batch]),torch.tensor([y for _,y in batch])


def datasets(seed):
    order=list(range(data.TRAIN_SIZE))
    random.Random(seed+7701).shuffle(order)
    record={}
    budgets=[]
    for regime in REGIMES:
        rows=list(data.training(seed,mixed=regime=='mixed'))
        assert len(rows)==len(order)
        stats=collections.Counter(k for x,_ in rows for k in x)
        labels=[y for _,y in rows]
        if regime=='uniform':
            ref=stats,labels
        else:
            assert ref==(stats,labels)
        budgets.append(sum(stats.values()))
        record[regime]=list(pack([rows[j] for j in order]))
    assert budgets[0]==budgets[1]
    return record,budgets[0]


def predict(model,ids,lengths):
    x=rms(model.embedding[ids])
    traces=[]
    for layer in model.layers:
        assert not layer.training
        x,trace=layer(x)
        traces.append(trace)
    last=x[torch.arange(len(ids)),lengths-1]
    return 18.*(unit(last)@unit(model.read.T).T),traces


@torch.no_grad()
def update_threshold(model,traces,valid):
    if model.kind in ('A','C'):
        for layer,trace in zip(model.layers,traces):
            layer.threshold.lerp_(trace[-1][valid].mean(0),.08 if layer.calibrated else 1.)
            layer.calibrated.fill_(True)


def fit(arm,seed,batches,deadline):
    torch.manual_seed(seed)
    model=build(arm)
    opt=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.001)
    history=[]
    for i,(ids,lengths,y) in enumerate(batches,1):
        if time.time()>=deadline:
            raise TimeoutError('Training deadline')
        opt.zero_grad(set_to_none=True)
        logits,tr=predict(model,ids,lengths)
        loss=F.cross_entropy(logits,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        model.project()
        if model.kind in ('A','C'):
            update_threshold(model,tr,torch.arange(ids.size(1))[None,:]<lengths[:,None])
        if i in (1,len(batches)) or i%200==0:
            history.append({'step':i,'ce':loss.item()})
    return model,history


@torch.inference_mode()
def evaluate(model,batches,n):
    hits=[]
    stats=[[0.,0.,0.] for _ in model.layers]
    count=0
    if model.kind!='signed':
        assert all(p.min()>=0 for p in model.parameters())
    for ids,lengths,y in batches:
        logits,traces=predict(model,ids,lengths)
        assert torch.isfinite(logits).all()
        if model.kind!='signed':
            assert logits.min()>=0
        valid=torch.arange(ids.size(1))[None,:]<lengths[:,None]
        count+=int(valid.sum())
        for stats_i,trace in zip(stats,traces):
            h=trace[0][valid].double()
            assert h.min()>=0
            stats_i[0]+=h.sum(0)
            stats_i[1]+=h.square().sum(0)
            stats_i[2]+=(h>0).sum(0)
        hits.append(logits.argmax(-1)==y)
    correct=torch.cat(hits).reshape(-1,n*2)
    layers=[]
    for sums,sq,active in stats:
        std=(sq/count-(sums/count).square()).clamp_min(0.).sqrt()
        layers.append(dict(units=len(std),silent=int((active==0).sum()),low_sd=int((std<1.e-5).sum()),
                           median_sd=float(std.median())))
    return dict(n_scenes=len(correct),scenes=int(correct.all(1).sum()),prompts=correct.numel(),
                correct=int(correct.sum()),valid_tokens=count,layers=layers)


def rate(rec,n,f):
    result=rec['scores'][str(n)][f]
    return result['scenes']/result['n_scenes']


def report(records):
    assert len(records)==len(ARMS)*2*len(SEEDS)
    write_json(OUT/'summary.json',records)
    by_id={(r['arm'],r['regime'],r['seed']):r for r in records}
    def group(arm,regime):
        return [by_id[(arm,regime,s)] for s in SEEDS]
    paired=[[rate(r,3,'brief') for r in group('tied_B',regime)] for regime in REGIMES]
    changes=[b-a for a,b in zip(*paired)]
    lines=['# Retrieval when sentences change length','',
        'The test asks about every person in the same scene and in reverse clause order. A three-owner scene requires six correct answers. Each column uses 450 scenes per model, shared across all seeds. Only mixed-length test scenes are scored. Results come from new models trained to output a single word.', '',
        '## Primary comparison for tied B','',
        'Each row compares two runs initialized identically. Both use the shortest unseen query, “item handled by NAME”. Changing the training layout also changes the variety of verbs within a story.', '',
        '| Seed | Same form in each story | Mixed forms | Change in percentage points |','|---|---:|---:|---:|']
    for i,seed in enumerate(SEEDS):
        raw=[by_id[('tied_B',regime,seed)]['scores']['3']['brief']['scenes'] for regime in REGIMES]
        lines.append(f'| {seed} | {raw[0]}/450 | {raw[1]}/450 | {100*changes[i]:+.2f} |')
    lines.extend(['', f'The median paired change was **{100*median(changes):+.2f} percentage points**. {sum(c>0 for c in changes)} of five seeds improved. The mixed curriculum reached 90% complete scenes in {sum(x>=.9 for x in paired[1])} of five runs.', '',
        '## All models','',
        'Median percentage of scenes solved over five seeds. “Full” uses a familiar question, “new” changes the wording at the same length and “brief” shortens the question by one word below the training minimum. Four owners exceeds the training range. Constant B is tied B with a fixed second-layer distance table.', '',
        '| Model | Training | Two full | Three full | Three new | Three brief | Four full | Four brief | Strong on three brief |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for arm in ARMS:
        for regime in REGIMES:
            rows=group(arm,regime)
            cols=[f'{100*median(rate(r,n,f) for r in rows):.2f}%' for n,f in
                  [(2,'full'),(3,'full'),(3,'alternate'),(3,'brief'),(4,'full'),(4,'brief')]]
            lines.append('| '+' | '.join([arm,regime,*cols,f"{sum(rate(r,3,'brief')>=.9 for r in rows)}/5"])+' |')
    lines.extend(['','## How to read this test','',
       'Every name and noun is familiar. Training never puts a reserved noun pair together. A lookup strategy that identifies a matching name and finds the next noun could solve this task. These results do not measure free-form answers or language modeling. Full records include prompt accuracy counts, both additional familiar frames, silent units and low-variation units at each layer.', '',
       '[Pre-run plan](../../VARIED.md) · [Data checks](../../VARIED_DATA.md) · [Code](../../varied_run.py) · [All counts and hashes](summary.json)',''])
    (OUT/'README.md').write_text('\n'.join(lines))


def run(deadline):
    inputs=sources()
    tests={str(n):{f:list(pack(rows,128)) for f,rows in data.heldout(n,mixed=True,split='test').items()}
           for n in (2,3,4)}
    assert all(sum(len(y) for _,_,y in batches)==450*2*int(n)
               for n,frames in tests.items() for batches in frames.values())
    results=[]
    for seed in SEEDS:
        batches,budget=datasets(seed)
        for arm in ARMS:
            for regime in REGIMES:
                if time.time()>=deadline:
                    raise TimeoutError('Queue deadline')
                stem=OUT/f'{arm}_{regime}_{seed}'
                pt=stem.with_suffix('.pt')
                meta=stem.with_suffix('.json')
                if meta.exists():
                    rec=json.loads(meta.read_text())
                    assert rec['sources']==inputs and rec['sha256']==digest(pt)
                else:
                    start=time.monotonic()
                    model,hist=fit(arm,seed,batches[regime],deadline)
                    elapsed=time.monotonic()-start
                    scores={n:{f:evaluate(model,b,int(n)) for f,b in tests[n].items()} for n in tests}
                    part=stem.with_suffix('.part')
                    torch.save(model.state_dict(),part)
                    part.replace(pt)
                    rec=dict(arm=arm,regime=regime,seed=seed,training_input_tokens=budget,
                        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        history=hist,train_seconds=elapsed,scores=scores,sha256=digest(pt),sources=inputs)
                    assert sources()==inputs
                    write_json(meta,rec)
                results.append(rec)
                print(seed,arm,regime,round(rec['train_seconds'],2),*(round(rate(rec,n,f),4)
                    for n,f in ((3,'full'),(3,'brief'),(4,'brief'))),flush=True)
    report(results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--deadline',required=True,type=int)
    args=parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.deadline)


if __name__=='__main__':
    main()
