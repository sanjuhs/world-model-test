"""Causal pointer on a frozen synthetic decoder. Two matched readouts, only one has word matches."""
import json
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F
from . import phase15_balanced as b

OUT=b.OUT
t=b.t
NAMES=('pointer','matches')


def match_scores(x,kernel):
    # At prediction i, each filter input is (x[i-r]==x[k+d]) with k+d < i-r.
    eq=(x[:,:,None]==x[:,None,:]).tril(-1)
    return F.conv2d(F.pad(eq[:,None].float(),(6,6,7,0)),kernel)[:,0]


class Head(nn.Module):
    def __init__(self,matches):
        super().__init__()
        self.gate=nn.Linear(64,1)
        self.query=nn.Linear(64,16,bias=False)
        self.key=nn.Linear(64,32,bias=False)
        nn.init.constant_(self.gate.bias,-1.)
        self.kernel=nn.Parameter(torch.zeros(1,1,8,13)) if matches else None

    def forward(self,x,h,ablate=False):
        # Match the implementation for all positions, including the current one.
        q=self.query(h)
        first,after=self.key(h).chunk(2,-1)
        sim=q@first.transpose(1,2)
        following=F.pad(after[:,1:],(0,0,0,1))
        sim=(sim+(q@following.transpose(1,2)).tril(-1))*.25
        if self.kernel is not None and not ablate:
            sim=sim+match_scores(x,self.kernel)
        future=torch.ones_like(sim,dtype=torch.bool).triu(1)
        return self.gate(h).sigmoid(),sim.masked_fill(future,-torch.inf).softmax(-1)


def distribution(head,x,h,base,ablate=False):
    gate,attention=head(x,h,ablate)
    return (base*(1.-gate)).scatter_add(2,x[:,None,:].expand_as(attention),gate*attention)


def gold_loss(head,x,h,base_gold,y):
    gate,attention=head(x,h)
    pointer_gold=(attention*(x[:,None,:]==y[:,:,None])).sum(-1)
    p=base_gold*(1-gate[:,:,0])+pointer_gold*gate[:,:,0]
    return -p[y!=-100].clamp_min(1e-35).log().mean()


def new_heads():
    result={}
    for name in NAMES:
        torch.manual_seed(101)
        result[name]=Head(name=='matches')
    return result


@torch.no_grad()
def frozen(net,x):
    state=net.encode(x)[0][-1]
    return net.norm(state),net.logits(state).softmax(-1)


def fit(net,rows,heads):
    opts={}
    for name,m in heads.items():
        groups=[dict(params=[p for k,p in m.named_parameters() if k!='kernel'],lr=.003)]
        if m.kernel is not None:
            groups.append(dict(params=[m.kernel],lr=.03))
        opts[name]=torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=.01,foreach=True)
    history=[]
    start=time.monotonic()
    for step,(x,y) in enumerate(rows,1):
        h,base=frozen(net,x)
        gold=base.gather(2,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        losses={}
        for name,m in heads.items():
            opt=opts[name]
            opt.zero_grad(set_to_none=True)
            loss=gold_loss(m,x,h,gold,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses[name]=loss.item()
        if step%500==0 or step in (1,25):
            history.append(dict(step=step,losses=losses,seconds=time.monotonic()-start))
            print(history[-1],flush=True)
    return history


@torch.no_grad()
def measure(net,heads,probes):
    values={k:[] for k in ('frozen','pointer','matches','ablated')}
    for i in range(0,len(probes),48):
        cases=probes[i:i+48]
        x=torch.tensor([prefix+tail[:-1] for prefix,tail in cases])
        y=torch.tensor([tail for _,tail in cases])
        # The CPU float32 vocabulary softmax showed row-sum error up to 2.5e-5.
        # Form probabilities in double precision for validation. The fitted weights
        # and original float32 training objective remain unchanged.
        state=net.encode(x)[0][-1]
        h=net.norm(state)
        base=net.logits(state).double().softmax(-1)
        for name in values:
            if name=='frozen':
                p=base
            else:
                m=heads['matches' if name=='ablated' else name]
                gate,att=m(x,h,name=='ablated')
                gate=gate.double()
                p=(base*(1-gate)).scatter_add(2,x[:,None,:].expand_as(att),gate*att.double())
            torch.testing.assert_close(p.sum(2),torch.ones_like(x,dtype=p.dtype),rtol=1e-5,atol=1e-5)
            suffix=p[:,-3:]
            logp=suffix.gather(2,y.unsqueeze(-1)).squeeze(-1).double().log().sum(1)
            exact=(suffix.argmax(2)==y).all(1)
            values[name].extend(zip(logp.tolist(),exact.tolist()))
    return {k:b.scores(v) for k,v in values.items()}


def run():
    rows,counts,probes,meta=b.stream()
    checkpoint=OUT/'depth_8.pt'
    orig=json.loads(checkpoint.with_suffix('.json').read_text())
    if orig['identity']['data']!=meta or orig['sha256']!=t.digest(checkpoint):
        raise ValueError('Changed reference')
    net=b.initialize(8,counts)
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['weights'])
    net.requires_grad_(False).eval()
    init=t.fingerprint(net)
    heads=new_heads()
    identity=dict(reference=orig['sha256'],code={p.name:t.digest(p) for p in
                  (Path(__file__),OUT/'COPY_PROTOCOL.md',Path(b.__file__))})
    path=OUT/'copy.pt'
    if path.is_file():
        saved=torch.load(path,map_location='cpu',weights_only=True)
        if saved['identity']!=identity:
            raise ValueError('Changed head protocol')
        for k,m in heads.items():
            m.load_state_dict(saved[k])
        history=saved['history']
    else:
        history=fit(net,rows,heads)
        t.base.save(path,dict(identity=identity,history=history,**{k:m.state_dict() for k,m in heads.items()}))
    original=OUT/'copy_first.pt'
    if original.is_file():
        first=torch.load(original,map_location='cpu',weights_only=True)
        for k,m in heads.items():
            for name,value in m.state_dict().items():
                if not torch.equal(first[k][name],value):
                    raise ValueError('Training replay drift')
        print('Both readouts reproduced their first weights bit for bit',flush=True)
    results={k:measure(net,heads,jobs) for k,jobs in probes.items()}
    if t.fingerprint(net)!=init or any(v['frozen']!=orig['results'][k] for k,v in results.items()):
        raise ValueError('Frozen greedy or likelihood mismatch')
    if history[-1]['step']!=3000:
        raise ValueError('Incomplete head fit')
    info=dict(identity=identity,history=history,sha256=t.digest(path),results=results,
              params={k:sum(p.numel() for p in m.parameters()) for k,m in heads.items()},
              kernel=heads['matches'].kernel.detach()[0,0].tolist())
    if path.with_suffix('.json').exists() and json.loads(path.with_suffix('.json').read_text())!=info:
        raise ValueError('Readout replay drift')
    t.p.write_json(path.with_suffix('.json'),info)
    print(results,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run()
