"""Replay fixed 250-step blocks from optimizer states without saving any new fit."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import torch
from . import phase15_train as train, phase15_snapshots as snaps

t=train.t
OUT=train.ROOT/'checks'


def wait(path):
    for _ in range(900):
        if path.exists():
            return
        time.sleep(2)
    raise TimeoutError(str(path))


def replay(arm):
    rows,_=train.data.data(arm=='contrast')
    net=t.initialize('relu_signed',101)
    spec=train.specification(arm,'relu_signed',101)
    opt=torch.optim.AdamW(net.parameters(),lr=spec['lr'],betas=(.9,.95),weight_decay=.01,foreach=True)
    out=[]
    history=train.path(arm).with_suffix('.progress')
    for start in range(0,7000,1000):
        if start:
            ck=snaps.OUT/f'{arm}_{start}.pt'
            wait(ck)
            state=torch.load(ck,map_location='cpu',weights_only=True)
            if state['spec']!=spec or state['history'][-1]['step']!=start:
                raise ValueError('Stale snapshot')
            net.load_state_dict(state['weights'])
            opt.load_state_dict(state['optimizer'])
        for step,(x,y,qa) in enumerate(rows[start:start+250],start+1):
            lr=spec['lr']*min(1.,step/200)*(.55+.45*math.cos(math.pi*step/t.STEPS))
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            total,ce,_=train.loss.objective(net,x,y,qa,arm)
            total.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True).item()
            opt.step()
            net.constrain()
            out.append(dict(step=step,grad=grad,questions=len(qa),ce=ce.item(),objective=total.item()))
        until=time.monotonic()+300
        while not history.exists() or json.loads(history.read_text())[-1]['step']<step:
            if time.monotonic()>until:
                raise TimeoutError('Missing progress record')
            time.sleep(2)
        ref=next(r for r in json.loads(history.read_text()) if r['step']==step)
        if (ref['grad'],ref['train_batch_ce'],ref['objective'])!=(grad,ce.item(),total.item()):
            raise ValueError('Replay diverged')
        t.p.write_json(OUT/f'clip_{arm}.json',dict(arm=arm,rows=out,code=t.digest(Path(__file__))))
        print(arm,step,len(out),'verified',flush=True)


def report():
    lines=['# Where does gradient clipping occur?', '',
           'This audit replays the first 250 updates in each block of 1,000, starting from the same initialization or saved optimizer state. Each replay ends with an exact match on the original loss, cross-entropy and gradient norm. Replays never contribute weights to a model. These 1,750 observations per arm are a systematic sample. Counts use pre-clipping norm above 1.','',
           '| Arm | Batch | Steps | Above 1 | Rate | Median norm | Median multiplier |',
           '|---|---|---:|---:|---:|---:|---:|']
    for arm in train.ARMS:
        saved=json.loads((OUT/f'clip_{arm}.json').read_text())
        rows=saved['rows']
        if len(rows)!=1750 or saved['code']!=t.digest(Path(__file__)):
            raise ValueError('Incomplete replay')
        for label,subset in [('All',rows),('QA present',[r for r in rows if r['questions']]),
                             ('No QA',[r for r in rows if not r['questions']])]:
            norms=[r['grad'] for r in subset]
            hits=sum(n>1 for n in norms)
            med=statistics.median(norms)
            scale=statistics.median(min(1.,1./(n+1e-6)) for n in norms)
            lines.append(f'| {arm} | {label} | {len(norms)} | {hits} | {hits/len(norms):.1%} | {med:.3f} | {scale:.3f} |')
    lines+=['', 'Global norm clipping scales the entire gradient of a minibatch together. These observations cannot establish the effect on the AdamW update or isolate the effect of answer weighting from the different types of text in QA-heavy minibatches.', '',
            '[Answer data](clip_answer.json) · [Contrast data](clip_contrast.json) · [Replay](../../../phase15_clip.py)', '']
    (OUT/'CLIPPING.md').write_text('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=(*train.ARMS,'report'))
    arm=parser.parse_args().arm
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if arm=='report':
        report()
    else:
        replay(arm)
