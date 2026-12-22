"""Capture transient optimizer snapshots locally for a reproducible clipping audit."""
from pathlib import Path
import os
import time
import torch
from . import phase15_train as train

OUT=train.ROOT/'checks'/'snapshots'


def watch():
    OUT.mkdir(parents=True,exist_ok=True)
    needed={(k,i) for k in train.ARMS for i in range(1000,7000,1000)}
    last={}
    until=time.monotonic()+1800
    while needed and time.monotonic()<until:
        for arm in train.ARMS:
            path=train.path(arm).with_suffix('.resume.pt')
            if not path.exists() or path.stat().st_mtime_ns==last.get(arm):
                continue
            last[arm]=path.stat().st_mtime_ns
            with path.open('rb') as f:
                saved=torch.load(f,map_location='cpu',weights_only=True)
            step=saved['history'][-1]['step']
            if (arm,step) not in needed:
                continue
            if saved['spec']!=train.specification(arm,'relu_signed',101):
                raise ValueError('Snapshot mismatch')
            dest=OUT/f'{arm}_{step}.pt'
            tmp=dest.with_suffix('.tmp')
            torch.save(saved,tmp)
            tmp.replace(dest)
            needed.discard((arm,step))
            print(arm,step,flush=True)
        if all(train.path(k).with_suffix('.json').exists() for k in train.ARMS):
            break
        time.sleep(2)
    if needed:
        raise RuntimeError(needed)


if __name__=='__main__':
    watch()
