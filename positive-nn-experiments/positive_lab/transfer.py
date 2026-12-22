"""Frozen exploratory owner-count and question-length test. See TRANSFER.md."""
from __future__ import annotations

from collections import Counter
import hashlib
import itertools
import json
import random
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F

from curriculum import binding as d
from .tying import build
from .distance import calibrate_next
from .progression import RUNS, ROOT, write_json

ARMS=('tied_B','C','tied_signed')
SEEDS=(181,193,211,223,239)
LENGTH=25
FRAMES={'full':'Item kept by','short':'Item by','long':'the Item kept by',
        'alternate':'kept by','by':'by','name':''}
CONDITIONS=('learned','constant')
OUT=RUNS/'transfer'


def pairs():
    with patch.object(d,'SEED',3997):
        return {tuple(sorted((a,b))):s for s,a,b in d._pairs()}


def scene(rng,n,rules,hold=None):
    nouns=list(hold or ())
    for word in rng.sample(d.NOUNS,len(d.NOUNS)):
        if len(nouns)==n:
            break
        if word not in nouns and all(rules[tuple(sorted((word,q)))]=='train' for q in nouns):
            nouns.append(word)
    assert len(nouns)==n
    rng.shuffle(nouns)
    names=rng.sample(d.NAMES,n)
    return list(zip(names,nouns))


def row(story,q,frame):
    context=' '.join(f'{who} kept the {item} .' for who,item in story)
    return d.encode(f'{context} {FRAMES[frame]} {q}'),d.INDEX[dict(story)[q]]


def training(seed):
    rng=random.Random(seed+55)
    rules=pairs()
    options=list(itertools.product((2,3), ('full','short','long')))
    sequence=(options*267)[:1600]
    rng.shuffle(sequence)
    for n,frame in sequence:
        batch=[]
        for _ in range(64):
            story=scene(rng,n,rules)
            batch.append(row(story,rng.choice(story)[0],frame))
        yield tuple(torch.tensor(x) for x in zip(*batch))


def heldout(n):
    rules=pairs()
    rng=random.Random(7102+n)
    layouts=[]
    seen=set()
    for hold,split in rules.items():
        if split!='test':
            continue
        for _ in range(16):
            while True:
                current=scene(rng,n,rules,hold)
                key=tuple(sorted(current))
                if key not in seen:
                    seen.add(key)
                    layouts.append(current)
                    break
    assert len(layouts)==400 and len({tuple(sorted(s)) for s in layouts})==400
    return {key:tuple(torch.tensor(x) for x in zip(*[
        row(order,who,key) for story in layouts for order in (story,story[::-1]) for who,_ in story
        ])) for key in FRAMES}


def create(arm,condition):
    m=build(arm).eval()
    for layer in m.layers:
        layer.bias=torch.nn.Parameter(torch.ones(layer.heads,LENGTH))
        p=torch.arange(LENGTH)
        layer.distance=(p[:,None]-p[None,:]).abs()
        layer.mask=torch.ones(LENGTH,LENGTH).tril(diagonal=-1)
        layer.mask[0,0]=1.
    if condition=='constant':
        m.layers[1].bias.requires_grad_(False)
    return m


def fit(arm,condition,seed,batches):
    torch.manual_seed(seed)
    model=create(arm,condition)
    opt=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.001)
    history=[]
    for step,(x,y) in enumerate(batches,1):
        opt.zero_grad(set_to_none=True)
        logits,tr=model(x)
        loss=F.cross_entropy(logits[-1],y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        model.project()
        calibrate_next(model,tr)
        if step==1 or step%100==0:
            history.append(dict(step=step,train_ce=float(loss.detach())))
    return model,history


@torch.inference_mode()
def score(model,x,y,n):
    correct=[]
    for ids,targets in zip(x.split(128),y.split(128)):
        outputs,tr=model(ids)
        assert torch.isfinite(outputs[-1]).all()
        if model.kind!='signed':
            assert all(t.min()>=0 for layer in tr for t in layer)
            assert min(p.min() for p in model.parameters())>=0 and outputs[-1].min()>=0
        correct.append(outputs[-1].argmax(-1)==targets)
    hits=torch.cat(correct).view(-1,n*2)
    return dict(accuracy=hits.double().mean().item(),scenes=hits.all(1).double().mean().item(),
                n_scenes=len(hits),prompts=hits.numel())


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    test={str(n):heldout(n) for n in (2,3,4)}
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
             [Path(__file__),ROOT/'TRANSFER.md',ROOT/'distance.py',ROOT/'tying.py',ROOT/'network.py',Path(d.__file__)]}
    reports=[]
    for seed in SEEDS:
        batches=list(training(seed))
        budget=sum(x.numel() for x,_ in batches)
        for arm,setting in itertools.product(ARMS,CONDITIONS):
            stem=OUT/f'{arm}_{setting}_{seed}'
            path=stem.with_suffix('.json')
            pt=stem.with_suffix('.pt')
            if path.exists():
                report=json.loads(path.read_text())
                assert report['sources']==sources and report['sha256']==hashlib.sha256(pt.read_bytes()).hexdigest()
            else:
                model,history=fit(arm,setting,seed,batches)
                scores={n:{f:score(model,x,y,int(n)) for f,(x,y) in cases.items()} for n,cases in test.items()}
                torch.save(model.state_dict(),pt)
                report=dict(arm=arm,setting=setting,seed=seed,scores=scores,history=history,
                        training_input_tokens=budget,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        sha256=hashlib.sha256(pt.read_bytes()).hexdigest(),sources=sources)
                write_json(path,report)
            reports.append(report)
            print(seed,arm,setting,*(report['scores'][str(n)][f]['scenes'] for n,f in
                [(2,'full'),(3,'full'),(3,'by'),(4,'full'),(4,'by')]),flush=True)
    write_json(OUT/'summary.json',reports)
    lines=['# Can the model retrieve items for more people?', '',
           'Each entry gives the median percentage of scenes solved completely across five fresh seeds. Every person must be answered correctly in both clause orders. Each frame reuses the same 400 scenes for that owner count. The second layer has either learned or constant distance preferences. Both layers retain content-based attention.', '',
           '| Model | Distance | Two, full | Three, full | Three, new wording | Three, by | Three, name | Four, full | Four, by | Strong on three, by |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm,setting in itertools.product(ARMS,CONDITIONS):
        group=[r for r in reports if r['arm']==arm and r['setting']==setting]
        def rates(n,f):
            return [r['scores'][str(n)][f]['scenes'] for r in group]
        cols=[f'{100*median(rates(n,f)):.2f}%' for n,f in [(2,'full'),(3,'full'),(3,'alternate'),(3,'by'),(3,'name'),(4,'full'),(4,'by')]]
        lines.append('| '+' | '.join([arm,setting,*cols,f"{sum(v>=.9 for v in rates(3,'by'))}/5"])+' |')
    lines+=['','Full means “Item kept by NAME”. New wording uses “kept by NAME” at a familiar length. “by NAME” and bare names are shorter than all training queries. The last column counts runs scoring at least 90% on the main unseen three-person condition. The four-person conditions have one more owner than any training story. The fact clauses use the same format throughout. New spacing and new syntax can fail independently.', '',
            '[Pre-run plan](../../TRANSFER.md) · [All scores by seed](summary.json) · [Training and evaluation code](../../transfer.py)','']
    (OUT/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
