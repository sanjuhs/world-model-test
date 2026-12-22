"""Matched v2 intervention fits. Keeps the Phase 1 weights immutable."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import torch

from . import phase1_train as t, phase15_data as data, phase15_loss as loss

ROOT=t.p.RUNS/'phase15'
OUT=ROOT/'lm'
ARMS=('answer','contrast')
KINDS=('relu_signed','semi_nonnegative')


def path(arm,kind='relu_signed',seed=101):
    if arm not in ARMS or kind not in KINDS or seed not in t.SEEDS:
        raise ValueError('Unknown arm, kind or seed')
    return OUT/f'{arm}_{kind}_{seed}.pt'


def specification(arm,kind,seed):
    spec=t.specification(kind,seed)
    files=(Path(__file__),Path(loss.__file__),Path(data.__file__),t.p.ROOT/'PHASE15.md')
    return dict(spec,arm=arm,coefficient=loss.ANSWER if arm=='answer' else loss.CONTRAST,
                reference=t.digest(t.path(kind,seed)),intervention={f.name:t.digest(f) for f in files})


def check_schedule(history,ref):
    def signature(h):
        return [(r['step'],r['targets'],r['lr']) for r in h]
    if signature(history)!=signature(ref['history'][:len(history)]):
        raise ValueError('Schedule or target count changed')


def load(arm,kind='relu_signed',seed=101):
    dest=path(arm,kind,seed)
    rec=json.loads(dest.with_suffix('.json').read_text())
    if rec['spec']!=specification(arm,kind,seed) or rec['sha256']!=t.digest(dest):
        raise ValueError('Wrong provenance')
    saved=torch.load(dest,map_location='cpu',weights_only=True)
    _,ref=t.load(kind,seed)
    check_schedule(rec['history'],ref)
    if (dict(saved['record'],sha256=rec['sha256'])!=rec or
            len(rec['history'])!=len(ref['history']) or
            any(rec[k]!=ref[k] for k in ('initial','common','parameters'))):
        raise ValueError('Incomplete or unmatched training')
    net=t.initialize(kind,seed)
    net.load_state_dict(saved['weights'])
    t.validate(net,kind)
    return net.eval(),rec


def fit(arm,kind='relu_signed',seed=101):
    dest=path(arm,kind,seed)
    if dest.exists():
        load(arm,kind,seed)
        return
    if kind!='relu_signed' or seed!=101:
        if json.loads((ROOT/'language.json').read_text())['winner']!=arm:
            raise ValueError('No winning intervention to replicate')
    spec=specification(arm,kind,seed)
    _,ref=t.load(kind,seed)
    net=t.initialize(kind,seed)
    t.validate(net,kind)
    if t.fingerprint(net)!=ref['initial'] or t.fingerprint(net,True)!=ref['common']:
        raise ValueError('Initial tensors changed')
    rows,stats=data.data(arm=='contrast')
    print('Verified stream, initial tensors and QA supervision',stats,flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=spec['lr'],betas=(.9,.95),weight_decay=.01,foreach=True)
    resume=dest.with_suffix('.resume.pt')
    history=[]
    first=seen=0
    elapsed=aux=0.
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        if saved['spec']!=spec:
            raise ValueError('Resume settings changed')
        net.load_state_dict(saved['weights'])
        opt.load_state_dict(saved['optimizer'])
        history=saved['history']
        check_schedule(history,ref)
        first,seen,elapsed,aux=(history[-1][k] for k in ('step','targets','seconds','extra_nll_sum'))
        if not 0<first<t.STEPS or seen!=sum(int((y!=-100).sum()) for _,y,_ in rows[:first]):
            raise ValueError('Resume budget mismatch')
        t.validate(net,kind)
    start=time.monotonic()
    for step,(x,y,qa) in enumerate(rows[first:],first+1):
        lr=spec['lr']*min(1.,step/200)*(.55+.45*math.cos(math.pi*step/t.STEPS))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        total,ce,extra=loss.objective(net,x,y,qa,arm)
        total.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        net.constrain()
        seen+=int((y!=-100).sum())
        aux+=extra
        if step in (1,25,t.STEPS) or step%250==0:
            seconds=elapsed+time.monotonic()-start
            history.append(dict(step=step,targets=seen,seconds=seconds,lr=lr,train_batch_ce=ce.item(),
                                objective=total.item(),extra_nll_sum=aux,grad=grad.item()))
            check_schedule(history,ref)
            t.p.write_json(dest.with_suffix('.progress'),history)
            print(arm,kind,seed,step,seen,round(seen/seconds),'tok/s',round(ce.item(),4),flush=True)
            if step%1000==0 and step<t.STEPS:
                t.validate(net,kind)
                t.base.save(resume,dict(spec=spec,weights=net.state_dict(),optimizer=opt.state_dict(),history=history))
    t.validate(net,kind)
    if seen!=t.TARGETS or spec!=specification(arm,kind,seed):
        raise ValueError('Changed training budget or inputs')
    rec=dict(spec=spec,parameters=sum(w.numel() for w in net.parameters()),history=history,
             initial=ref['initial'],common=ref['common'],supervision=stats)
    t.base.save(dest,dict(record=rec,weights=net.state_dict()))
    t.p.write_json(dest.with_suffix('.json'),dict(rec,sha256=t.digest(dest)))
    load(arm,kind,seed)
    resume.unlink(missing_ok=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('arm',choices=ARMS)
    cli.add_argument('--kind',choices=KINDS,default='relu_signed')
    cli.add_argument('--seed',type=int,choices=t.SEEDS,default=101)
    args=vars(cli.parse_args())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with path(**args).with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(**args)
