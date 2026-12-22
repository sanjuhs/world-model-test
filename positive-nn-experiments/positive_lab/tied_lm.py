"""Exploratory tied B and tied signed on all v1 tokens. Run separately from the primary."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from unittest.mock import patch

import torch

from . import progression as p
from .network import weight

ARMS=('tied_B','tied_signed')


class TiedLM(p.ProgressiveLM):
    """Both models have C's shapes. The signed arm uses unconstrained factors."""
    def __init__(self,kind,dim,layers):
        if kind not in ARMS:
            raise ValueError(kind)
        super().__init__('C',dim,layers)
        self.kind='signed' if kind=='tied_signed' else 'B'
        if self.kind=='signed':
            self.embedding=torch.nn.Parameter(weight(dim,self.vocab,False).detach().T.contiguous())
            self.read=weight(dim,self.vocab,False)
        self._adapt(0)

    def _adapt(self,start):
        d=self.dim
        for layer in self.layers[start:]:
            layer.kind=self.kind
            if self.kind=='signed':
                layer.positive=False
                layer.q=weight(d,d,False)
                layer.vo=weight(d,2*d,False)
                layer.up=weight(d,5*d,False)
            assert layer.cp and not hasattr(layer,'k')
            layer.eval()

    def grow(self):
        start=len(self.layers)
        kind=self.kind
        # Instantiate C's raw factor shapes. Remap the *new* blocks only.
        try:
            self.kind='C'
            super().grow()
        finally:
            self.kind=kind
        self._adapt(start)
        return list(self.layers[start:].parameters())


def train(deadline,threads):
    torch.set_num_threads(threads)
    out=p.RUNS/'tied64'
    out.mkdir(exist_ok=True,parents=True)
    info={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (
        p.ROOT/'network.py',p.ROOT/'progression.py',p.ROOT/'tied_lm.py',p.DATA/'manifest.json')}
    record=out/'sources.json'
    if record.exists():
        assert json.loads(record.read_text())==info
    else:
        p.write_json(record,info)
    # The patch is local to this process. Primary code and runs are immutable.
    with patch.object(p,'ProgressiveLM',TiedLM):
        for seed in (101,202,303):
            cfg=argparse.Namespace(kinds=list(ARMS),seeds=[seed],stages=4,limit=None,width=64,
                fixed_depth=0,threads=threads,batch=24,lr=.003,final_only=False,tag='tied64',
                deadline=deadline)
            for stage in range(1,5):
                if time.time()>=deadline:
                    return
                data=p.dataset(stage,'train')
                val=p.dataset(stage,'val')
                for arm in ARMS:
                    p.train_one(cfg,arm,seed,stage,data,val,out)
    print('Tied language queue complete',flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--deadline',type=int,required=True)
    args.add_argument('--threads',type=int,default=2)
    cli=args.parse_args()
    train(cli.deadline,cli.threads)
