"""Matched 128-wide growth pilot on the same shuffled v1 minibatches as mixed64.
Context stays 128. Only feature width changes. Seed 101 is exploratory.
"""
import argparse
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
from unittest.mock import patch
import torch
from . import progression as p
from .controls import schedule
from .phase2_train import KINDS, OUT, metric, load, origin, sha
from .tied_lm import TiedLM

def main():
    torch.set_num_threads(2)
    out=OUT/'width128'
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    inputs=[Path(__file__),p.ROOT/'tied_lm.py',p.ROOT/'network.py',p.ROOT/'progression.py',
        p.DATA/'manifest.json',p.RUNS/'mixed64'/'schedule.json']
    hashes={s.name:sha(s) for s in inputs}
    if (out/'sources.json').exists(): assert json.loads((out/'sources.json').read_text())==hashes
    else: p.write_json(out/'sources.json',hashes)
    batches=schedule([p.dataset(i,'train') for i in range(1,5)])
    val=[p.dataset(i,'val') for i in range(1,5)]
    seed=101
    settings=argparse.Namespace(kinds=KINDS,seeds=[seed],width=128,fixed_depth=0,threads=2,
        batch=24,lr=.003,final_only=False,tag='phase2/width128',deadline=None,limit=None)
    for stage,train in enumerate(batches,1):
        for kind in ('C','tied_B','signed'):
            with (patch.object(p,'ProgressiveLM',TiedLM) if kind=='tied_B' else nullcontext()):
                p.train_one(settings,kind,seed,stage,train,val[stage-1],out)
            cp=p.checkpoint_path(out,kind,seed,stage)
            assert json.loads(cp.with_suffix('.json').read_text())['targets']==sum(
                int((y!=p.IGNORE).sum()) for _,y,_ in train)
            if stage==4:
                all_val=sum(val,[])
                results={}
                for width,ck in [(64,origin(kind,seed)),(128,cp.with_suffix('.pt'))]:
                    net=load(ck)
                    results[width]=dict(metric(net,all_val),parameters=sum(w.numel() for w in net.parameters()))
                p.write_json(out/f'{kind}_paired.json',results)
                print('paired',kind,results,flush=True)
if __name__=='__main__': main()
