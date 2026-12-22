"""Prospectively specified exploratory factor-tying experiment. See TYING.md."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from curriculum import binding, flex
from .network import Tiny, weight
from .distance import reframe, schedule, calibrate_next
from .run import tensors, DEFAULT
from .flex_run import score

SEEDS = (83, 97, 109, 127, 149)
ARMS = ('signed','B','C','tied_B','tied_signed')
OUT = DEFAULT/'tying'
FILES = [Path(__file__),Path(__file__).with_name('TYING.md'),Path(flex.__file__),
         Path(binding.__file__)] + [Path(__file__).with_name(f) for f in
                                    ['network.py','flex_run.py','distance.py','run.py']]


def fresh():
    with patch.object(binding, 'SEED', 2539), patch.object(flex, 'SEED', 2539):
        raw = flex.make_data()
    sets = {}
    for k in ['train','val','test','stress']:
        sets[k] = {tuple(sorted([row['answer'],row['other']])) for row in raw[k]}
    assert sets['stress']==sets['test']
    assert list(map(len,sets.values()))==[250,25,25,25]
    assert len(set.union(*sets.values()))==300
    return {k:tensors(raw[k]) for k in sets}


def build(arm, d=48):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ('signed','B','C'):
        return Tiny(arm,50,dim=d)
    net=Tiny('C',50,dim=d)
    if arm=='tied_B':
        # Preserve C's actual modules, CP value map and q=k. The 'kind'
        # switch in Block.forward chooses only the feedforward activation.
        net.kind = 'B'
        for block in net.layers:
            block.kind='B'
    else:
        net.kind='signed'
        net.embedding=torch.nn.Parameter(weight(d,50,False).detach().T.contiguous())
        net.read=weight(d,50,False)
        for b in net.layers:
            b.kind='signed'
            b.positive=False
            b.q=weight(d,d,False)
            b.vo=weight(d,2*d,False)
            b.up=weight(d,5*d,False)
    assert all(b.cp and not hasattr(b,'k') for b in net.layers)
    return net


def train(arm,seed,data):
    torch.manual_seed(seed)
    model=build(arm).eval()
    assert sum(p.numel() for p in model.parameters())==41720
    order=torch.Generator().manual_seed(seed+177)
    opt=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.001)
    x,y,_=data['train']
    views={key:reframe(x,key) for key in ('original','alt_train')}
    log=[]
    for step,frame in enumerate(schedule(seed,'varied',1000),1):
        idx=torch.randint(len(y),(64,),generator=order)
        opt.zero_grad(set_to_none=True)
        outputs,traces=model(views[frame][idx])
        loss=F.cross_entropy(outputs[-1],y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        model.project()
        calibrate_next(model,traces)
        if step%200==0:
            log.append(dict(step=step,val=score(model,data['val'])))
    return model,log


@torch.inference_mode()
def assess(model,data):
    result={'ordinary':score(model,data['test'])}
    x,y,z=data['stress']
    for frame in ('original','short','new_12','name_only'):
        result[frame]=score(model,(reframe(x,frame),y,z))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--threads',type=int,default=1)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True,exist_ok=True)
    data=fresh()
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}
    for seed in SEEDS:
        for arm in ARMS:
            stem=OUT/f'{arm}_{seed}'
            dest=stem.with_suffix('.json')
            pt=stem.with_suffix('.pt')
            if dest.exists():
                obj=json.loads(dest.read_text())
                assert source==obj['sources'] and hashlib.sha256(pt.read_bytes()).hexdigest()==obj['sha256']
                continue
            model,log=train(arm,seed,data)
            result=assess(model,data)
            torch.save(dict(arm=arm,seed=seed,state_dict=model.state_dict()),pt)
            rec=dict(seed=seed,arm=arm,sources=source,sha256=hashlib.sha256(pt.read_bytes()).hexdigest(),
                     history=log,scores=result)
            tmp=stem.with_suffix('.part')
            tmp.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
            tmp.replace(dest)
            print(seed,arm,{k:round(v[-1]['four'],3) for k,v in result.items()},flush=True)


if __name__=='__main__':
    main()
