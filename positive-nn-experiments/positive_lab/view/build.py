"""Copy frozen CP checkpoints into the browser experiment and verify against Torch."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from curriculum.binding import make_data, VOCAB
from positive_lab.tying import build

HERE=Path(__file__).resolve().parent
MODELS=['primary48/C_17','distance/C_17_fixed','distance/C_17_varied','tied_primary/tied_B_17']


def bundle():
    models=[]
    for model in MODELS:
        path=HERE.parent/'runs'/f'{model}.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['kind'] in ('C','tied_B') and ck['vocab']==VOCAB
        sd=ck['state_dict']
        weights=[sd['embedding'],sd['read'].T]
        for i in range(2):
            weights.extend(sd[f'layers.{i}.{k}'] for k in ('q','vo','up','bias','threshold'))
        packed=np.concatenate([w.numpy().ravel() for w in weights]).astype('<f4')
        assert np.isfinite(packed).all() and packed.min()>=0
        models.append(dict(path=model,kind=ck['kind'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           data=base64.b64encode(packed.tobytes()).decode()))
    cases={}
    for row in make_data()['test'][::2]:
        ids=row['ids']
        cases.setdefault(tuple(sorted((ids[3],ids[8]))),ids)
    cases=sorted(cases.values(),key=lambda x: ('apple' not in (VOCAB[x[3]],VOCAB[x[8]]),VOCAB[x[3]],VOCAB[x[8]]))
    assert len(cases)==25
    return dict(models=models,vocab=VOCAB,cases=cases)


@torch.no_grad()
def verify(payload, js):
    torch.set_num_threads(1)
    from positive_lab.mechanism import Replay, exchange
    from types import SimpleNamespace
    rows=[]
    for case in payload['cases']:
        for swap in [False, True]:
            ids=case.copy()
            if swap:
                ids[0],ids[5]=ids[5],ids[0]
            rows.append(ids)
    test=[]
    for i,path in enumerate(MODELS):
        net=build(payload['models'][i]['kind']).eval()
        net.load_state_dict(torch.load(HERE.parent/'runs'/f'{path}.pt',map_location='cpu',weights_only=True)['state_dict'])
        for cut,restore in [((),False),((11,),False),((11,),True),((10,),False),((10,11),False),((10,11,12),False)]:
            ids=torch.tensor(rows)
            p=torch.arange(14)
            if cut:
                keep=[j for j in range(14) if j not in cut]
                ids=ids[:,keep]
                p=p[keep] if restore else torch.arange(len(keep))
            for layer in net.layers:
                layer.distance=(p[:,None]-p[None,:]).abs()
            replay=Replay(net,SimpleNamespace(ids=ids))
            patch=exchange(replay.p,torch.arange(len(ids))^1,[0,1])
            for strength in (0.,.55,1.):
                logits=replay.attention(replay.p*(1-strength)+patch*strength)
                for tokens,ys in zip(ids.tolist(),logits.tolist()):
                    test.append([i,tokens,restore,strength,ys])
    verify_js=js+"""
const fs=require('fs')
const {payload,tests}=JSON.parse(fs.readFileSync(0,'utf8'))
const run=makeEngine(payload)
let maximum=0, flips=0
for(const [i,tokens,restore,strength,ys] of tests){
 const out=run(i,tokens,restore,strength)[1]
 maximum=Math.max(maximum,...ys.map((v,j)=>Math.abs(v-out.logits[j])))
 if (out.top!==ys.indexOf(Math.max(...ys))) flips++
}
console.log(JSON.stringify({examples:tests.length,max_abs_logit_error:maximum,different_winners:flips}))
"""
    result=json.loads(subprocess.check_output(['node','-e',verify_js],input=json.dumps(dict(payload=payload,tests=test)).encode()))
    print(result)
    assert result['max_abs_logit_error']<1e-4 and result['different_winners']==0
    (HERE/'parity.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    content=bundle()
    js=(HERE/'infer.js').read_text()
    verify(content,js)
    if (HERE/'viewer.html').exists():
        source=(HERE/'viewer.html').read_text().replace('/*ENGINE*/',js).replace('/*DATA*/',json.dumps(content,separators=(',',':')))
        assert len(source.encode())<1000000
        (HERE/'owner-experiment.html').write_text(source)
