"""Nonnegative adaptive gate follow-up. See HILL.md. No test access."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
from . import network as n, progression as p
from .network import rms,unit
from .tied_primary import ForwardAudit

OUT=p.RUNS/'hill64'
ARMS=('hill_C','linear_C','hill_A')
SEEDS=(101,202,303)


def gate(z,mean):
    # Each column of up has norm one and the incoming state norm is at
    # most sqrt(64). Eighth powers and their sums fit comfortably in fp32.
    power=z.square().square().square()
    scale=(mean+.0001).square().square().square()
    return z*(power/(power+scale))


class HillBlock(n.Block):
    linear=False

    def forward(self,x,ablate=None,no_attention=False):
        assert not self.training and self.positive
        batch,t,d=x.shape
        def heads(v):
            return v.view(batch,t,self.heads,d//self.heads).transpose(1,2)
        q=unit(heads(x@self.q))
        k=q if self.cp else unit(heads(x@self.k))
        scores=12.*(q@k.transpose(-2,-1))
        logits=scores+4.*self.bias[:,self.distance[:t,:t]]
        a=logits.exp()*self.mask[:t,:t]
        a=a/a.sum(-1,keepdim=True)
        values=heads(x if self.cp else x@self.v)
        mixed=(a@values).transpose(1,2).reshape(batch,t,d)
        delta=(mixed@self.vo)@self.vo.T if self.cp else mixed@self.o
        att_update=rms(delta)
        u=rms(x+(0. if no_attention else 1.)*att_update)
        z=u@self.up
        h=z if self.linear else gate(z,self.threshold)
        if ablate is not None:
            h=h*ablate
        out=h@(self.up.T if self.cp else self.down)
        y=rms(u+.35*rms(out))
        return y,(h,a,att_update,y,u,z)


class HillLM(p.ProgressiveLM):
    def __init__(self,kind,dim,layers):
        if kind not in ARMS:
            raise ValueError(kind)
        with patch.object(n,'Block',HillBlock):
            super().__init__(kind[-1],dim,layers)
        self.arm=kind
        self._mode()

    def _mode(self):
        for layer in self.layers:
            assert isinstance(layer,HillBlock)
            layer.linear=self.arm=='linear_C'
            layer.eval()

    def grow(self):
        with patch.object(p,'Block',HillBlock):
            result=super().grow()
        self._mode()
        return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {path.name:digest(path) for path in (Path(__file__),p.ROOT/'HILL.md',p.ROOT/'network.py',
        p.ROOT/'progression.py',p.ROOT/'tied_primary.py',p.DATA/'manifest.json')}


@torch.inference_mode()
def replay(arm,seed,stage,val):
    stem=p.checkpoint_path(OUT,arm,seed,stage)
    cp=stem.with_suffix('.pt')
    meta=stem.with_suffix('.json')
    path=OUT/'checks'/f'{stem.name}.json'
    if path.is_file():
        rec=json.loads(path.read_text())
        assert rec['checkpoint']==digest(cp) and rec['record']==digest(meta)
        return
    checkpoints=torch.load(cp,weights_only=True,map_location='cpu')
    info=json.loads(meta.read_text())
    assert (info['kind'],info['seed'],info['stage'])==(arm,seed,stage)
    assert info['parameters']==524289+2*stage*33024
    model=HillLM(arm,64,stage*2).eval()
    model.load_state_dict(checkpoints['weights'])
    assert all(torch.isfinite(x).all() and x.min()>=0 for x in model.state_dict().values() if x.is_floating_point())
    audit=ForwardAudit()
    with audit:
        for ids,_,_ in (val[0],val[-1]):
            model(ids)
    p.write_json(path,dict(arm=arm,seed=seed,stage=stage,checkpoint=digest(cp),record=digest(meta),
                          forward=audit.ops,rows=len(val[0][0])+len(val[-1][0])))


def train(deadline,threads):
    torch.set_num_threads(threads)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'checks').mkdir(exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes=sources()
        record=OUT/'sources.json'
        if record.exists():
            assert json.loads(record.read_text())==hashes
        else:
            p.write_json(record,hashes)
        with patch.object(p,'ProgressiveLM',HillLM):
            for seed in SEEDS:
                cfg=argparse.Namespace(kinds=list(ARMS),seeds=[seed],stages=4,limit=None,width=64,
                    fixed_depth=0,threads=threads,batch=24,lr=.003,final_only=False,tag=OUT.name,
                    deadline=deadline)
                for stage in range(1,5):
                    if time.time()>=deadline:
                        return
                    data=p.dataset(stage,'train')
                    val=p.dataset(stage,'val')
                    for arm in ARMS:
                        if time.time()>=deadline:
                            return
                        assert sources()==hashes
                        p.train_one(cfg,arm,seed,stage,data,val,OUT)
                        replay(arm,seed,stage,val)
        print('Adaptive gate queue complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',required=True,type=int)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    train(args.deadline,args.threads)
