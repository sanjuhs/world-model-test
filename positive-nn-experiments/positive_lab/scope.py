"""Structured positive and signed associative lookup. Read SCOPE.md before use."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from curriculum import scope_data as d
from . import varied_run as prior
from .network import Tiny,weight,unit
from .progression import ROOT,RUNS,write_json
from .tied_primary import ForwardAudit

SEEDS=(331,347,359,373,389)
MEMORIES=tuple(f'{sign}_{scope}' for sign in ('positive','signed') for scope in ('sentence','six','all'))
ARMS=MEMORIES+('tied_B','signed')
OUT=RUNS/'scope'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {p.name:digest(p) for p in (Path(__file__),Path(d.__file__),ROOT/'SCOPE.md',
            ROOT/'network.py', ROOT/'progression.py',ROOT/'varied_run.py',ROOT/'tied_primary.py',
            ROOT.parent/'curriculum/varied_owners.py',ROOT.parent/'curriculum/binding.py')}


def mask(ids,scope):
    t=ids.shape[1]
    index=torch.arange(t)
    # The difference is only an index, never a hidden state.
    prior_word=index[None,:]<index[:,None]
    if scope=='all':
        return prior_word.expand(len(ids),t,t)
    if scope=='six':
        return (prior_word & (index[None,:]+6>=index[:,None])).expand(len(ids),t,t)
    if scope=='sentence':
        stop=(ids==d.INDEX['.'])
        segment=stop.long().cumsum(1)
        return prior_word & (segment[:,:,None]==segment[:,None,:]) & ~stop[:,None,:]
    raise ValueError(scope)


class Memory(nn.Module):
    def __init__(self,arm,dim=48):
        super().__init__()
        if arm not in MEMORIES:
            raise ValueError(arm)
        self.scope=arm.split('_')[1]
        self.positive=arm.startswith('positive')
        v=len(d.VOCAB)
        self.key=weight(dim,v,self.positive)
        self.value=weight(dim,v,self.positive)
        self.read=weight(dim,v,self.positive)
        self.strength=nn.Parameter(torch.ones(v))
        self.priority=nn.Parameter(torch.ones(v))
        self.project()

    @torch.no_grad()
    def project(self):
        for param in (self.key,self.value,self.read):
            if self.positive:
                param.clamp_(min=1.e-5)
            param.div_(param.norm(dim=0,keepdim=True).clamp_min(1e-8))
        for param in (self.strength,self.priority):
            param.clamp_(.001,4.)

    def forward(self,ids,lengths,edit='clean'):
        assert edit in ('clean','blind','flat')
        keys=self.key.T[ids]
        query=keys[torch.arange(len(ids)),lengths-1]
        context=mask(ids,self.scope).float()@(keys*self.strength[ids].unsqueeze(-1))
        similarity=(unit(context)*query[:,None,:]).sum(-1)
        scores=(0. if edit=='blind' else 12.)*similarity
        scores=scores+(0. if edit=='flat' else 4.)*self.priority[ids]
        eligible=torch.arange(ids.size(1))[None,:]+1<lengths[:,None]
        attention=scores.exp()*eligible
        attention=attention/attention.sum(1,keepdim=True)
        read=(self.value.T[ids]*attention.unsqueeze(-1)).sum(1)
        logits=18.*(unit(read)@self.read)
        return logits,attention


def create(arm,seed):
    torch.manual_seed(seed)
    if arm in MEMORIES:
        return Memory(arm).eval()
    if arm not in ('tied_B','signed'):
        raise ValueError(arm)
    net=Tiny('C' if arm=='tied_B' else arm,len(d.VOCAB),d.MAX_LENGTH)
    if arm=='tied_B':
        net.kind='B'
        for block in net.layers:
            block.kind='B'
    return net.eval()


def train_batches(seed):
    rows=list(d.training(seed))
    assert len(rows)==d.TRAIN_SIZE==99900
    random.Random(seed+4781).shuffle(rows)
    return list(prior.pack(rows)),sum(len(x) for x,_ in rows)


def fit(arm,seed,batches,deadline):
    net=create(arm,seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.001)
    history=[]
    for step,(ids,ns,y) in enumerate(batches,1):
        if time.time()>=deadline:
            raise TimeoutError('training deadline')
        opt.zero_grad(set_to_none=True)
        logits,_=net(ids,ns) if arm in MEMORIES else prior.predict(net,ids,ns)
        loss=F.cross_entropy(logits,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        net.project()
        if step in (1,len(batches)) or step%200==0:
            history.append(dict(step=step,ce=loss.item()))
    return net,history


def load(arm,seed,src):
    pt=OUT/f'{arm}_{seed}.pt'
    meta=pt.with_suffix('.json')
    rec=json.loads(meta.read_text())
    assert rec['sources']==src and rec['sha256']==digest(pt)
    assert (rec['arm'],rec['seed'])==(arm,seed) and rec['history'][-1]['step']==(d.TRAIN_SIZE+63)//64
    net=create(arm,seed)
    net.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True))
    assert all(torch.isfinite(p).all() for p in net.parameters())
    if arm=='tied_B' or arm.startswith('positive_'):
        assert all(p.min()>=0 for p in net.parameters())
    return net,rec


def train(deadline):
    src=sources()
    for seed in SEEDS:
        batches,count=train_batches(seed)
        for arm in ARMS:
            if time.time()>=deadline:
                raise TimeoutError('queue deadline')
            pt=OUT/f'{arm}_{seed}.pt'
            if pt.with_suffix('.json').exists():
                _,rec=load(arm,seed,src)
                assert rec['training_input_tokens']==count
                continue
            start=time.monotonic()
            net,history=fit(arm,seed,batches,deadline)
            elapsed=time.monotonic()-start
            assert src==sources()
            part=pt.with_suffix('.tmp')
            torch.save(net.state_dict(),part)
            part.replace(pt)
            rec=dict(arm=arm,seed=seed,history=history,sources=src,sha256=digest(pt),
                     parameters=sum(p.numel() for p in net.parameters()),seconds=elapsed,training_input_tokens=count)
            write_json(pt.with_suffix('.json'),rec)
            print('trained',arm,seed,round(elapsed,1),'s',history[-1],flush=True)


@torch.inference_mode()
def assess(net,batches,n,edit='clean',audit=None):
    preds=[]
    correct=[]
    for ids,ns,y in batches:
        if isinstance(net,Memory):
            if audit is not None:
                with audit:
                    logits,_=net(ids,ns,edit)
            else:
                logits,_=net(ids,ns,edit)
        else:
            assert edit=='clean' and audit is None
            logits,_=prior.predict(net,ids,ns)
        assert torch.isfinite(logits).all()
        preds.append(logits.argmax(-1))
        correct.append(preds[-1]==y)
    hits=torch.cat(correct).reshape(-1,n*2)
    result=dict(correct=int(hits.sum()),prompts=hits.numel(),scenes=int(hits.all(1).sum()),n_scenes=len(hits))
    return result,torch.cat(preds),hits


def compare(clean,swap):
    hits,other=clean[2],swap[2]
    assert hits.shape==other.shape and hits.size(1)==6
    both=hits&other
    return dict(both_changed=int(both[:,[0,1,3,4]].sum()),affected=4*len(hits),
                both_fixed=int(both[:,[2,5]].sum()),unaffected=2*len(hits),
                all_twelve=int(both.all(1).sum()),n_scenes=len(hits))


def check_cases(raw):
    assert set(raw)==set(d.OWNERS)
    for case,rows in raw.items():
        assert len(rows)==450*2*d.OWNERS[case]
        assert all(len(x)<=d.MAX_LENGTH for x,_ in rows)
    for j,((x,y),(other,z)) in enumerate(zip(raw['brief3'],raw['swap3'],strict=True)):
        assert x[-1]==other[-1] and len(x)==len(other)
        assert sum(i!=k for i,k in zip(x,other))==2
        assert (y!=z)==(j%3!=2)


def score_all():
    src=sources()
    models=[load(arm,seed,src) for seed in SEEDS for arm in ARMS]
    assert len(models)==40
    raw=d.cases(split='test')
    check_cases(raw)
    batches={k:list(prior.pack(rows,128)) for k,rows in raw.items()}
    results=[]
    for net,rec in models:
        arm=rec['arm']
        seed=rec['seed']
        audit=ForwardAudit() if arm.startswith('positive_') else None
        stats={case:assess(net,items,d.OWNERS[case],audit=audit if case=='brief3' else None)
               for case,items in batches.items()}
        row=dict(arm=arm,seed=seed,sha256=rec['sha256'],parameters=rec['parameters'],
                 seconds=rec['seconds'],training_input_tokens=rec['training_input_tokens'],
                 scores={k:out[0] for k,out in stats.items()},swap=compare(stats['brief3'],stats['swap3']))
        if audit is not None:
            row['operations']=audit.ops
        row['before']=assess(create(arm,seed),batches['brief3'],3)[0]
        if arm in MEMORIES:
            for edit in ('blind','flat'):
                row[edit]=assess(net,batches['brief3'],3,edit=edit)[0]
            assert row['blind']['scenes']==0
            row['strength']={word:float(v) for word,v in zip(d.VOCAB,net.strength.detach())}
            row['priority']={word:float(v) for word,v in zip(d.VOCAB,net.priority.detach())}
        row['example']={case:[d.VOCAB[i] for i in stats[case][1][:3]] for case in ('brief3','swap3')}
        results.append(row)
        print('scored',arm,seed,row['scores']['brief3'],row['swap']['all_twelve'],flush=True)
    examples={case:[dict(prompt=d.decode(x),target=d.VOCAB[y]) for x,y in raw[case][:3]] for case in ('brief3','swap3')}
    write_json(OUT/'summary.json',dict(sources=src,records=results,examples=examples))
    from .scope_report import render
    render()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--deadline',type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'summary.json').exists():
            raise FileExistsError('This cohort was already evaluated')
        train(args.deadline)
        if time.time()<args.deadline:
            score_all()


if __name__=='__main__':
    main()
