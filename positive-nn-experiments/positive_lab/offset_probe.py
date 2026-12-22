"""Post hoc, frozen causal intervention on the multi-owner benchmark.

Leave all tokens and the attention mask untouched. At the final query position,
change only the distances used for attending to the fact prefix in one or both
blocks. A gap of 2 makes "by NAME" as far from the facts as "Item kept by NAME".
No donor, weights, or answer IDs participate in the edit.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from statistics import median
import torch
from . import transfer as t
from .progression import write_json

OUT=t.RUNS/'offset_probe'
POLICIES={'clean':(0,0),'first':(2,0),'second':(0,2),'both':(2,2),
          'nearer':(-1,-1),'within_range':(1,1)}


@contextmanager
def edit(net,n_people,steps):
    n=5*n_people
    saved=[]
    try:
        for layer,change in zip(net.layers,steps,strict=True):
            d=layer.distance
            saved.append((layer,d))
            if change:
                tmp=d.clone()
                tmp[n+1,:n]+=change
                assert 0<=int(tmp.min()) and int(tmp.max())<layer.bias.shape[1]
                layer.distance=tmp
        yield
    finally:
        for layer,dist in saved:
            layer.distance=dist


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    data={n:t.heldout(n)['by'] for n in (3,4)}
    sources={name:sha(t.ROOT/name) for name in
             ['offset_probe.py','network.py','tying.py','transfer.py']}
    observed=[]
    for rec in json.loads((t.OUT/'summary.json').read_text()):
        arm,setting,seed=rec['arm'],rec['setting'],rec['seed']
        stem=f'{arm}_{setting}_{seed}'
        dest=OUT/f'{stem}.json'
        pt=t.OUT/f'{stem}.pt'
        assert rec['sha256']==sha(pt)
        assert all(rec['sources'][f]==sources[f] for f in ('network.py','tying.py','transfer.py'))
        if dest.is_file():
            cached=json.loads(dest.read_text())
            if cached['sha256']==rec['sha256'] and cached['sources']==sources:
                observed.append(cached)
                continue
        model=t.create(arm,setting)
        model.load_state_dict(torch.load(pt,weights_only=True,map_location='cpu'))
        obj={k:rec[k] for k in ('arm','setting','seed','sha256')}
        obj.update(sources=sources,results={})
        for n,(x,y) in data.items():
            scores={}
            for mode,shift in POLICIES.items():
                with edit(model,n,shift):
                    scores[mode]=t.score(model,x,y,n)
            assert scores['clean']==rec['scores'][str(n)]['by']
            if setting=='constant':
                assert scores['clean']==scores['second'] and scores['first']==scores['both']
            obj['results'][str(n)]=scores
        print(stem,[round(s['scenes'],4) for s in obj['results']['3'].values()],flush=True)
        write_json(dest,obj)
        observed.append(obj)
    assert len(observed)==30
    write_json(OUT/'summary.json',observed)
    notes=['# Is the question-length failure in the first or second layer?', '',
           'This exploratory intervention keeps “by NAME” and every story word fixed. At the final query only, increase the distances to the story by two in layer 1, layer 2, or both. The distance to “by” stays fixed. This places the query at the distance of “Item kept by NAME” without adding the missing tokens. The shorter control subtracts one and the intermediate control adds one in both layers. No answer, donor prompt or parameter update is used.', '',
           'All 30 [multi-owner models](../transfer/README.md) are frozen. Each cell is the median percentage of 400 scenes answered completely across the five seeds. Every named person must be answered correctly in both clause orders. A successful run meets the original 90% criterion on three-person scenes. This analysis followed inspection of the failures. It reuses the same stories and cannot serve as an independent benchmark.','']
    for n in ('3','4'):
        notes+=['## '+n+' people','',
                '| Model | Layer 2 bias | Original | Shift 1st | Shift 2nd | Shift both | Both −1 | Both +1 | ≥90% after both +2 |',
                '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for arm in t.ARMS:
            for setting in t.CONDITIONS:
                group=[x['results'][n] for x in observed if x['setting']==setting and x['arm']==arm]
                assert len(group)==5
                cols=[f"{100*median(x[m]['scenes'] for x in group):.2f}%" for m in POLICIES]
                strong=sum(x['both']['scenes']>=.90 for x in group)
                notes.append('| '+' | '.join([arm,setting,*cols,f'{strong}/5'])+' |')
        notes.append('')
    notes+=['With constant layer 2 bias, changing layer 2 distances cannot affect predictions. We checked this null intervention separately for each checkpoint and reproduced all unmodified scores. This control uses the known boundary between evidence and query. A model could still use position within fact clauses to join a person and an item.', '',
            '[Per-seed scores, counts and hashes](summary.json) · [Probe code](../../offset_probe.py)','']
    (OUT/'README.md').write_text('\n'.join(notes))


if __name__=='__main__':
    run()
