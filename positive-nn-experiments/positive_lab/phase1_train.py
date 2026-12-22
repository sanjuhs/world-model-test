"""Phase 1. Matched from-scratch language models on v2 wave 1."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from curriculum import loader
from . import phase0_train as base, phase2_train as v2, progression as p
from .phase0_model import Phase0LM

ROOT = p.RUNS/'phase1'
OUT = ROOT/'lm'
DATA = v2.V2
KINDS = ('semi_nonnegative','relu_signed','true_transformer')
SEEDS = (101,202,303)
STEPS, TARGETS = 7002, 10_000_536
MANIFEST = 'ff7915f9411ccf6f61f5527cd457896b8d04ba34e9309b8a0326e9e62ca82dfd'
INDEX = '8cd055706a25b0fdb448e2770b1e04a924b820ac9d9af3389dfc812e64d5db21'
digest = base.digest


def path(kind,seed):
    if kind not in KINDS or seed not in SEEDS:
        raise ValueError('Not a primary Phase 1 cell')
    return OUT/f'{kind}_{seed}.pt'


def specification(kind,seed):
    path(kind,seed)
    if digest(DATA/'manifest.json') != MANIFEST:
        raise ValueError('v2 manifest changed')
    m=json.loads((DATA/'manifest.json').read_text())
    if digest(DATA/'tokenizer.json') != m['tokenizer'] or m['parts']['train_1']['tokens'] != TARGETS:
        raise ValueError('Wrong tokenizer or budget')
    for ext,sha in m['parts']['train_1']['sha256'].items():
        if digest(DATA/('train_1'+ext))!=sha:
            raise ValueError('Changed training file')
    paths=[Path(__file__),Path(base.__file__),Path(v2.__file__),Path(loader.__file__),
           Path(p.__file__),p.ROOT/'phase0_model.py',p.ROOT/'network.py']
    return dict(kind=kind,seed=seed,shape=base.SHAPE,manifest=MANIFEST,wave=1,
                steps=STEPS,targets=TARGETS,shuffle=INDEX,batch=24,lr=.003,
                sources={q.name:digest(q) for q in paths},bias='wave1-log1p',
                torch=str(torch.__version__),numpy=np.__version__,threads=1)


def model(kind,seed):
    if kind not in KINDS:
        raise ValueError(kind)
    torch.manual_seed(seed)
    # Signed ReLU starts from the exact Transformer tensors. The block already
    # dispatches GELU by name, and clips down only for semi_nonnegative.
    net=Phase0LM('true_transformer' if kind=='relu_signed' else kind,**base.SHAPE)
    if kind=='relu_signed':
        net.kind=kind
        for layer in net.layers:
            layer.kind=kind
    return net


def initialize(kind,seed):
    net=model(kind,seed)
    ids=np.fromfile(DATA/'train_1.bin',dtype='<u2')
    counts=np.bincount(ids,minlength=net.vocab)
    if len(ids)!=TARGETS or len(counts)!=net.vocab:
        raise ValueError('Incorrect wave 1 counts')
    with torch.no_grad():
        net.bias.copy_(torch.from_numpy(np.log1p(counts)))
    return net


def fingerprint(net,skip_down=False):
    h=hashlib.sha256()
    for name,v in net.named_parameters():
        if not (skip_down and name.endswith('.down')):
            h.update(name.encode()+b'\0'+v.detach().numpy().tobytes())
    return h.hexdigest()


def data():
    rows=v2.batches('fresh',1)
    h=hashlib.sha256()
    n=0
    for x,y,_ in rows:
        h.update(x.numpy().tobytes())
        h.update(y.numpy().tobytes())
        n+=int((y!=loader.IGNORE).sum())
    if len(rows)!=STEPS or n!=TARGETS or h.hexdigest()!=INDEX:
        raise ValueError('Changed batch order or budget')
    return rows


def validate(net,kind):
    base.validate(net)
    if net.kind!=kind or net.strict or any(b.kind!=kind or b.positive for b in net.layers):
        raise ValueError('Wrong activation path')
    if sum(w.numel() for w in net.parameters())!=922688:
        raise ValueError('Wrong parameter count')
    if kind!='semi_nonnegative' and any((b.down>=0).all() for b in net.layers):
        raise ValueError('Unexpected sign constraint')


def load(kind,seed):
    dest=path(kind,seed)
    rec=json.loads(dest.with_suffix('.json').read_text())
    if rec['spec']!=specification(kind,seed) or rec['sha256']!=digest(dest):
        raise ValueError('Wrong provenance or weights')
    saved=torch.load(dest,map_location='cpu',weights_only=True)
    if rec!=dict(saved['record'],sha256=rec['sha256']):
        raise ValueError('Training record changed')
    last=rec['history'][-1]
    if (last['step'],last['targets'])!=(STEPS,TARGETS):
        raise ValueError('Incomplete fit')
    net=initialize(kind,seed)
    if rec['initial']!=fingerprint(net) or rec['common']!=fingerprint(net,True):
        raise ValueError('Initialization changed')
    net.load_state_dict(saved['weights'])
    validate(net,kind)
    return net.eval(),rec


def fit(kind,seed):
    dest=path(kind,seed)
    if dest.is_file():
        load(kind,seed)
        return
    spec=specification(kind,seed)
    net=initialize(kind,seed)
    validate(net,kind)
    initial,common=fingerprint(net),fingerprint(net,True)
    rows=data()
    opt=torch.optim.AdamW(net.parameters(),lr=spec['lr'],betas=(.9,.95),weight_decay=.01,foreach=True)
    resume=dest.with_suffix('.resume.pt')
    history=[]
    first=seen=0
    elapsed=0.
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        if saved['spec']!=spec:
            raise ValueError('Resume settings changed')
        net.load_state_dict(saved['weights'])
        opt.load_state_dict(saved['optimizer'])
        history=saved['history']
        first,seen,elapsed=(history[-1][k] for k in ('step','targets','seconds'))
        if not 0<first<STEPS or seen!=sum(int((y!=loader.IGNORE).sum()) for _,y,_ in rows[:first]):
            raise ValueError('Resume budget mismatch')
        validate(net,kind)
    start=time.monotonic()
    for step,(x,y,_) in enumerate(rows[first:],first+1):
        lr=spec['lr']*min(1.,step/200)*(.55+.45*math.cos(math.pi*step/STEPS))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        valid=y!=loader.IGNORE
        scores=net.logits(net.encode(x)[0][-1][valid])
        gold=y[valid]
        loss=F.cross_entropy(scores,gold)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        net.constrain()
        seen+=gold.numel()
        if step in (1,25,STEPS) or step%250==0:
            seconds=elapsed+time.monotonic()-start
            history.append(dict(step=step,targets=seen,seconds=seconds,lr=lr,train_batch_ce=loss.item(),grad=grad.item()))
            p.write_json(dest.with_suffix('.progress'),history)
            print(kind,seed,step,seen,round(seen/seconds),'tok/s',round(loss.item(),4),flush=True)
            if step%1000==0 and step<STEPS:
                validate(net,kind)
                base.save(resume,dict(spec=spec,weights=net.state_dict(),optimizer=opt.state_dict(),history=history))
    validate(net,kind)
    if seen!=TARGETS or spec!=specification(kind,seed):
        raise ValueError('Changed training budget or inputs')
    rec=dict(spec=spec,parameters=sum(w.numel() for w in net.parameters()),
             history=history,initial=initial,common=common)
    base.save(dest,dict(record=rec,weights=net.state_dict()))
    p.write_json(dest.with_suffix('.json'),dict(rec,sha256=digest(dest)))
    load(kind,seed)
    resume.unlink(missing_ok=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('kind',choices=KINDS)
    cli.add_argument('--seed',type=int,required=True,choices=SEEDS)
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with path(**vars(args)).with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(**vars(args))
