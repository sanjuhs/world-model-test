"""Retrain with both queries and reversed clauses, then test unseen combinations."""
import json
import hashlib
from pathlib import Path
import argparse
import torch
from torch.nn import functional as F
from curriculum import flex
from .network import Tiny
from .run import tensors, DEFAULT, BASE


@torch.inference_mode()
def score(model, split):
    model.eval()
    x,y,other=split
    top=[]
    for batch in x.split(128):
        logits,traces = model(batch)
        assert all(torch.isfinite(s).all() for s in logits)
        if model.kind!='signed':
            assert all(p.min()>=0 for p in model.parameters())
            assert all(t.min()>=0 for trace in traces for t in trace)
        top.append(torch.stack(logits))
    out=[]
    for matrix in torch.cat(top,dim=1):
        prediction=matrix.argmax(-1)
        correct=(prediction==y)
        out.append(dict(accuracy=correct.float().mean().item(),
                        four=correct.view(-1,4).all(1).float().mean().item(),
                        two=correct.view(-1,2).all(1).float().mean().item(),
                        ce=F.cross_entropy(matrix,y).item(),
                        flip=(prediction[::2]!=prediction[1::2]).float().mean().item()))
    return out


def train(data,kind,seed,steps,width,depth,lr,out):
    torch.manual_seed(seed)
    order=torch.Generator().manual_seed(seed+177)
    net=Tiny(kind,50,dim=width,layers=depth)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001)
    x,y,_=data['train']
    history=[]
    for i in range(steps):
        net.train()
        idx=torch.randint(len(y),(64,),generator=order)
        opt.zero_grad(set_to_none=True)
        logits,_=net(x[idx])
        loss=F.cross_entropy(logits[-1],y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        net.project()
        if (i+1)%200==0:
            val=score(net,data['val'])
            history.append(dict(step=i+1,val=val))
            print(kind,seed,i+1,'val',round(val[-1]['four'],3),flush=True)
    result={name:score(net,data[name]) for name in ['val','test','stress']}
    report=dict(kind=kind,seed=seed,dim=width,depth=depth,steps=steps,lr=lr,batch=64,history=history,
                parameters=sum(p.numel() for p in net.parameters()),scores=result,
                source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [
                   BASE/'network.py',Path(__file__),BASE.parent/'curriculum/flex.py']})
    torch.save(dict(state_dict=net.state_dict(),kind=kind,vocab=flex.binding.VOCAB,dim=width,layers=depth),
               out/f'{kind}_{seed}.pt')
    (out/f'{kind}_{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(kind,seed,'all-four',[(s,round(d[-1]['four'],3)) for s,d in result.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--kinds',nargs='+',default=['C','signed','A','B'])
    p.add_argument('--seeds',type=int,nargs='+',default=[17,29,41,53,67])
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--depth',type=int,default=2)
    p.add_argument('--lr',type=float,default=.007)
    p.add_argument('--tag',default='flex48')
    args=p.parse_args()
    torch.set_num_threads(2)
    raw=flex.make_data()
    data={s:tensors(raw[s]) for s in ['train','val','test','stress']}
    out=DEFAULT/args.tag
    out.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        for kind in args.kinds:
            if not (out/f'{kind}_{seed}.json').exists():
                train(data,kind,seed,args.steps,args.width,args.depth,args.lr,out)
