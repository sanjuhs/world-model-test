"""A small decoder-only pretraining run on the real four-stage curriculum.
Only the previous batch sets activation thresholds. Padding and overlapping
story context never count as target tokens. Model weights stay local.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import math
import time
from pathlib import Path
import random
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F
from .network import Tiny, Block, unit, rms
from curriculum.loader import DATA, windows, IGNORE, _pad

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'runs'
VOCAB=4096


def dataset(stage,split,batch=24,limit=None):
    """Group by length inside each stage. Every nonpadding target is scored once."""
    path=DATA/f'{split}_{stage}'
    buf=np.memmap(path.with_suffix('.bin'),mode='r',dtype='<u2')
    bins=defaultdict(list)
    rng=random.Random(146+stage)
    count=0
    with path.with_suffix('.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            if limit and count>=limit:
                break
            ids=buf[row['offset']:row['offset']+row['tokens']]
            for x,y in windows(ids,row['mode'],128):
                bins[(len(x)-1)//8].append((x,y,row['mode']=='lm'))
                count+=int((y!=IGNORE).sum())
    if not limit:
        assert count==len(buf)
    batches=[]
    for bucket in bins.values():
        for start in range(0,len(bucket),batch):
            items=bucket[start:start+batch]
            x,y=_pad([(x,y) for x,y,_ in items])
            valid=y!=IGNORE
            lm=np.array([flag for _,_,flag in items])[:,None]
            batches.append((torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy((lm & valid)[valid])))
    rng.shuffle(batches)
    return batches


class ProgressiveLM(Tiny):
    def __init__(self, kind,dim,layers):
        super().__init__(kind,VOCAB,128,dim,layers,heads=2)
        self.register_buffer('gain',torch.ones(layers))
        self.temperature=torch.nn.Parameter(torch.tensor(1.))
        # Keep original block's in-forward calibration OFF even during training.
        # We update calibrated statistics only after all losses were computed.
        self.layers.eval()

    def train(self,mode=True):
        super().train(mode)
        self.layers.eval()
        return self

    def grow(self):
        size=len(self.layers)
        self.layers.extend([Block(self.dim,2,128,self.kind) for _ in range(2)])
        self.gain=torch.cat([self.gain,torch.zeros(2)])
        # Do not touch the existing weights on a depth transition.
        for layer in self.layers[size:]:
            layer.eval()
            layer.project()
        return list(self.layers[size:].parameters())

    def encode(self,ids):
        x=rms(self.embedding[ids])
        states, traces=[],[]
        for i,layer in enumerate(self.layers):
            assert not layer.training
            z, trace=layer(x)
            # A nonnegative convex blend gives exact identity at growth.
            if self.gain[i].item()==1.:
                x=z
            else:
                x=(1.-self.gain[i])*x + self.gain[i]*z
            states.append(x)
            traces.append(trace)
        return states,traces

    def logits(self,state):
        return (18.*self.temperature*unit(state)) @ unit(self.read.T).T

    @torch.no_grad()
    def step_threshold(self,traces,valid):
        if self.kind in ('A','C'):
            for layer,trace in zip(self.layers,traces):
                sample=trace[-1][valid].mean(0)
                layer.threshold.lerp_(sample,.05 if layer.calibrated else 1.)
                layer.calibrated.fill_(True)

    @torch.no_grad()
    def constrain(self):
        self.project()
        self.temperature.clamp_(.25,4.)

    def forward(self,ids):
        return self.logits(self.encode(ids)[0][-1])


@torch.inference_mode()
def evaluate(net, batches, exits=False):
    net.eval()
    history=[]
    layers=len(net.layers)
    totals=torch.zeros((layers,2),dtype=torch.float64)
    counts=torch.zeros(2,dtype=torch.int64)
    fires=[torch.zeros(b.up.shape[1],dtype=torch.long) for b in net.layers]
    sizes=[torch.zeros(b.up.shape[1],dtype=torch.float64) for b in net.layers]
    moments=torch.zeros((layers,3),dtype=torch.float64)
    correct=0
    nonnegative=net.kind!='signed'
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ArithmeticError('nonfinite weights')
    if nonnegative and min(p.min().item() for p in net.parameters())<0:
        raise ArithmeticError('negative weights')
    for x,y,lm in batches:
        hidden,traces=net.encode(x)
        valid=y!=IGNORE
        gold=y[valid]
        counts[1]+=lm.sum()
        counts[0]+=(~lm).sum()
        for i,(state,trace) in enumerate(zip(hidden,traces)):
            if nonnegative and any(v.min().item()<0 for v in trace):
                raise ArithmeticError('negative forward state')
            h=trace[0][valid]
            fires[i] += (h>1e-6).sum(0)
            sizes[i] += h.sum(0)
            moments[i,0] += h.square().sum()
            moments[i,1] += trace[2][valid].square().sum()
            moments[i,2] += (state[valid]-(hidden[i-1][valid] if i else rms(net.embedding[x[valid]]))).square().sum()
            if exits or i+1==layers:
                scores=net.logits(state[valid])
                losses=F.cross_entropy(scores,gold,reduction='none')
                if not torch.isfinite(losses).all() or (nonnegative and scores.min()<0):
                    raise ArithmeticError('bad logits or loss')
                totals[i,0]+=losses[~lm].sum()
                totals[i,1]+=losses[lm].sum()
                if i==layers-1:
                    correct+=int((scores.argmax(-1)==gold).sum())
    n=int(counts.sum())
    for i,f in enumerate(fires):
        p=sizes[i]/sizes[i].sum().clamp_min(1e-8)
        rec=dict(layer=i+1,units=len(f),silent=int((f==0).sum()),
                 firing_rate=float(f.double().mean()/n),effective=float(1./p.square().sum()) if p.sum()>0 else 0.,
                 attention_rms=math.sqrt(moments[i,1].item()/n/net.dim),
                 update_rms=math.sqrt(moments[i,2].item()/n/net.dim))
        if exits or i==layers-1:
            rec.update(ce=float(totals[i].sum()/n),ppl=math.exp(float(totals[i].sum()/n)),
                       prose_ce=float(totals[i,1]/counts[1]) if counts[1] else None,
                       exercises_ce=float(totals[i,0]/counts[0]) if counts[0] else None)
        history.append(rec)
    return dict(targets=n,prose_targets=int(counts[1]),next_token_accuracy=correct/n,layers=history)


def checkpoint_path(out,kind,seed,stage):
    return out/f'{kind}_{seed}_s{stage}'


def write_json(path,obj):
    temp=path.with_suffix('.part')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def train_one(args,kind,seed,stage,data,val,out):
    path=checkpoint_path(out,kind,seed,stage)
    if path.with_suffix('.json').exists() and path.with_suffix('.pt').exists():
        print('complete',path.name,flush=True)
        return
    torch.manual_seed(seed+stage-1)
    rng=random.Random(100*seed+stage)
    t0=time.monotonic()
    if stage==1:
        net=ProgressiveLM(kind,args.width,args.fixed_depth or 2)
        opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.01,betas=(.9,.95))
    else:
        previous=torch.load(checkpoint_path(out,kind,seed,stage-1).with_suffix('.pt'),map_location='cpu',weights_only=True)
        assert previous['width']==args.width and previous['kind']==kind and previous['stage']==stage-1
        net=ProgressiveLM(kind,args.width,previous['depth'])
        net.load_state_dict(previous['weights'])
        saved_groups=previous['optimizer']['param_groups']
        params=list(net.parameters())
        grouping=[]
        for g in saved_groups:
            n=len(g['params'])
            grouping.append(dict(params=params[:n]))
            params=params[n:]
        assert not params
        opt=torch.optim.AdamW(grouping,lr=args.lr,weight_decay=.01,betas=(.9,.95))
        opt.load_state_dict(previous['optimizer'])
        if not args.fixed_depth:
            with torch.no_grad():
                sentinel=val[0][0][:2]
                before=net(sentinel)
                new=net.grow()
                assert torch.equal(before,net(sentinel)), 'growth changed logits'
            opt.add_param_group(dict(params=new))
    n_batches=len(data)
    warmup=max(2,min(100,n_batches//10))
    path.parent.mkdir(parents=True,exist_ok=True)
    start=evaluate(net,val[:6])
    log=[]
    tokens=0
    for step,(x,y,_) in enumerate(data,1):
        if args.deadline and step%10==1 and time.time()>=args.deadline:
            raise TimeoutError('local study deadline')
        net.train()
        if stage>1 and not args.fixed_depth:
            net.gain[-2:]=min(1.,step/warmup)
        lr=args.lr*min(1.,step/warmup)*(.25+.75*(1+math.cos(math.pi*step/n_batches))*.5)
        for g in opt.param_groups:
            g['lr']=lr
        valid=y!=IGNORE
        target=y[valid]
        opt.zero_grad(set_to_none=True)
        states,traces=net.encode(x)
        scores=net.logits(states[-1][valid])
        final_ce=F.cross_entropy(scores,target)
        loss=final_ce
        if not args.final_only and len(states)>1:
            chosen=rng.randrange(len(states)-1)
            early=F.cross_entropy(net.logits(states[chosen][valid]),target)
            loss=.8*final_ce+.2*early
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        net.constrain()
        net.step_threshold(traces,valid)
        tokens+=target.numel()
        if step in (1,25,n_batches) or step%200==0:
            row=dict(step=step,tokens=tokens,loss=loss.item(),final_ce=final_ce.item(),grad=grad.item(),
                     seconds=time.monotonic()-t0,validation=evaluate(net,val[:6]))
            log.append(row)
            write_json(path.with_suffix('.progress'),log)
            print(path.name,step,'/',n_batches,'targets',tokens,'tok/s',int(tokens/row['seconds']),
                  'val slice CE',round(row['validation']['layers'][-1]['ce'],3),'silent',
                  [r['silent'] for r in row['validation']['layers']],flush=True)
    end=evaluate(net,val,exits=True)
    result=dict(kind=kind,seed=seed,width=args.width,depth=len(net.layers),stage=stage,
                parameters=sum(p.numel() for p in net.parameters()),targets=tokens,
                start_slice=start,steps=n_batches,history=log,validation=end,
                elapsed=time.monotonic()-t0,settings=vars(args),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), ROOT/'network.py',DATA/'manifest.json')})
    torch.save(dict(kind=kind,seed=seed,stage=stage,width=args.width,depth=len(net.layers),
                    weights=net.state_dict(),optimizer=opt.state_dict()),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path.with_suffix('.pt'))
    write_json(path.with_suffix('.json'),result)
    print(path.name,'done',tokens,'targets','PPL',round(end['layers'][-1]['ppl'],3),
          'seconds',round(result['elapsed'],1),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kinds',nargs='+',default=['signed','C','B','A'])
    p.add_argument('--seeds',type=int,nargs='+',default=[101])
    p.add_argument('--stages',type=int,choices=(1,2,3,4),default=4)
    p.add_argument('--limit',type=int)
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--fixed-depth',type=int,default=0)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--final-only',action='store_true')
    p.add_argument('--tag',required=True)
    p.add_argument('--deadline',type=float)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    out=RUNS/args.tag
    for stage in range(1,args.stages+1):
        data=dataset(stage,'train',args.batch,args.limit)
        val=dataset(stage,'val',args.batch,min(12000,args.limit) if args.limit else None)
        for seed in args.seeds:
            for kind in args.kinds:
                train_one(args,kind,seed,stage,data,val,out)

if __name__=='__main__':
    main()
