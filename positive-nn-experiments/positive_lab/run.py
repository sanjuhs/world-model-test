"""Train answer-only models on a paired word-level benchmark. No external services."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from .network import Tiny
from curriculum.binding import make_data

BASE = Path(__file__).resolve().parent
DEFAULT = BASE / 'runs'


def tensors(rows):
    assert all(a['group']==b['group'] and a['answer']==b['other'] and b['answer']==a['other']
               for a,b in zip(rows[::2],rows[1::2]))
    return tuple(torch.tensor([r[k] for r in rows]) for k in ('ids','answer','other'))


@torch.no_grad()
def evaluate(model,data,**kw):
    model.eval()
    ids, y, distractor = data
    results, exposure, activity, amin, amax, rmin = [],[],[],[],[],[]
    for batch in ids.split(128):
        exits,traces=model(batch,**kw)
        pred=torch.stack(exits)
        if not torch.isfinite(pred).all():
            raise ValueError('non-finite output')
        if model.kind != 'signed':
            if pred.min() < 0 or any(p.min()<0 for p in model.parameters()):
                raise ValueError('negative logits or parameters')
        results.append(pred)
        for i,(h,a,att,y_state,u,z) in enumerate(traces):
            if len(activity)==i:
                activity.append(torch.zeros(h.shape[-1]))
                exposure.append(torch.zeros(h.shape[-1]))
                amin.append(float('inf'))
                amax.append(0.)
                rmin.append(float('inf'))
            for v in (h,a,att,y_state,u,z):
                if not torch.isfinite(v).all() or (model.kind!='signed' and v.min()<0):
                    raise ValueError('bad model state')
            activity[i] += (h>1.e-6).sum((0,1))
            exposure[i] += h.sum((0,1))
            amin[i]=min(amin[i],float(att.square().mean().sqrt()))
            amax[i]=max(amax[i],float(h.max()))
            rmin[i]=min(rmin[i],float(y_state.min()))
    scores = torch.cat(results,1)
    summary = []
    for i,s in enumerate(scores):
        rows=torch.arange(len(y))
        correct = s.argmax(-1)==y
        wins=s[rows,y]>s[rows,distractor]
        p = exposure[i]/exposure[i].sum().clamp_min(1.e-9)
        summary.append(dict(ce=F.cross_entropy(s,y).item(),accuracy=correct.float().mean().item(),
            pair=correct.view(-1,2).all(1).float().mean().item(), forced=wins.float().mean().item(),
            forced_pair=wins.view(-1,2).all(1).float().mean().item(),
            never_fired=int((activity[i]==0).sum()), units=len(p),
            effective_units=float(1./p.square().sum()) if p.sum()>0 else 0.,
            fire_rate=float(activity[i].mean()/ids.numel()), min_att_rms=amin[i],
            max_activity=amax[i],min_state=rmin[i]))
    return summary


def fit(args, data, kind, seed):
    t0=time.monotonic()
    torch.manual_seed(seed)
    order=torch.Generator().manual_seed(seed+127)
    net=Tiny(kind, len(data['vocab']), dim=args.width, layers=args.depth)
    optim=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.001)
    hist=[]
    train_x,train_y,_=data['train']
    for step in range(args.steps+1):
        if step in {0, 1, 25, args.steps} or step%100==0:
            metrics=evaluate(net,data['val'])
            hist.append(dict(step=step,validation=metrics))
            m=metrics[-1]
            print(kind, seed, step,'val',round(m['accuracy'],3),'both',round(m['pair'],3),
                  'CE',round(m['ce'],3),'silent', [e['never_fired'] for e in metrics],flush=True)
        if step==args.steps:
            break
        net.train()
        j=torch.randint(len(train_y),(args.batch,),generator=order)
        optim.zero_grad(set_to_none=True)
        exits,_=net(train_x[j])
        loss=F.cross_entropy(exits[-1],train_y[j])
        if args.aux and len(exits)>1:
            loss=.9*loss+.1*sum(F.cross_entropy(s,train_y[j]) for s in exits[:-1])/(len(exits)-1)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        net.project()
    model_id=f'{kind}_{seed}'
    scores=dict(train=evaluate(net,tuple(t[:2000] for t in data['train'])), validation=hist[-1]['validation'])
    if args.test:
        scores['test']=evaluate(net,data['test'])
        scores['test_no_attention']=evaluate(net,data['test'],no_attention=True)
        mask=[torch.zeros(layer.up.shape[1]) for layer in net.layers]
        scores['test_no_mlp']=evaluate(net,data['test'],masks=mask)
    output=dict(config={k:v for k,v in vars(args).items() if k not in ('kinds','seeds')},
                seed=seed,kind=kind,params=sum(p.numel() for p in net.parameters()), history=hist, scores=scores,
                training_examples_seen=args.batch*args.steps,seconds=time.monotonic()-t0,
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    (BASE/'network.py',BASE/'run.py',BASE.parent/'curriculum/binding.py')})
    out=DEFAULT/args.tag
    out.mkdir(exist_ok=True,parents=True)
    torch.save(dict(state_dict=net.state_dict(),vocab=data['vocab'],kind=kind,
                    dim=args.width,layers=args.depth),out/f'{model_id}.pt')
    (out/f'{model_id}.json').write_text(json.dumps(output,indent=2)+'\n')
    print('finished',kind,seed,round(output['seconds'],2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--kinds',nargs='+',default=['signed','A','B','C'])
    p.add_argument('--seeds',type=int,nargs='+',default=[11])
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--depth',type=int,default=2)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--lr',type=float,default=.007)
    p.add_argument('--test',action='store_true')
    p.add_argument('--aux',action='store_true')
    p.add_argument('--tag',required=True)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    raw=make_data()
    data={s:tensors(raw[s]) for s in ('train','val','test')}
    data['vocab']=raw['vocab']
    for seed in args.seeds:
        for kind in args.kinds:
            fit(args,data,kind,seed)


if __name__=='__main__':
    main()
