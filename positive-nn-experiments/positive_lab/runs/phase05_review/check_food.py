"""Post hoc checks of the cited Food mask and v2 probe coverage. Validation and training only.

Run from positive-nn-experiments with PYTHONPATH=. .venv/bin/python -B positive_lab/runs/phase05_review/check_food.py
"""
import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from tokenizers import Tokenizer

from positive_lab import phase05_features as f, phase05_score as s


def coverage(raw, meta):
    ids=meta['ids']
    counts={}
    for split,stages in [('train', [1]), ('val', range(1,5))]:
        hits,docs,total,n=Counter(),Counter(),0,0
        for stage in stages:
            stem=s.V2/f'{split}_{stage}'
            for ext,h in raw['parts'][stem.name]['sha256'].items():
                assert s.base.digest(stem.with_suffix(ext)) == h
            stream=np.memmap(stem.with_suffix('.bin'),dtype='<u2',mode='r')
            for row in map(json.loads,stem.with_suffix('.jsonl').open()):
                if row['source'] not in ('stories','creative','dialogue'):
                    continue
                assert row['split']==split and row['stage']==stage
                start=row['offset']
                seq=stream[start:start+row['tokens']].tolist()
                hits.update(seq)
                docs.update(set(seq))
                total+=len(seq)
                n+=1
        counts[split]=dict(tokens=total,documents=n,words={w:dict(hits=hits[i],docs=docs[i])
                            for w,i in zip(meta['words'],ids,strict=True)})
    return counts


def margins(net, state, removed, y, groups):
    logits=net.logits(state)
    changed=net.logits(removed)
    divisor=torch.sqrt(state.square().mean(1,keepdim=True)+net.norm.eps)
    locked=(removed/divisor*net.norm.weight)@net.read+net.bias
    torch.testing.assert_close((state/divisor*net.norm.weight)@net.read+net.bias,logits,rtol=1e-4,atol=2e-5)
    def score(z):
        p=z.log_softmax(1)
        return torch.stack([p.gather(1,y[:,None]).squeeze(1)]+
                           [100*p[:,group].exp().sum(1) for group in groups],1)
    return torch.cat([score(logits)-score(z) for z in (changed,locked)],dim=1)


@torch.inference_mode()
def run():
    meta=f.inputs()
    old=json.loads((f.OUT/'semi_nonnegative_101.json').read_text())
    net,rec=f.train.load('semi_nonnegative',101)
    assert old['key']['inputs']==meta and old['key']['checkpoint_sha256']==rec['sha256']
    masks=[m for m in old['result']['masks'] if m['category']=='Food']
    units=[169,181,195,125]
    assert len(masks)==2 and all(sorted(m['selected'])==sorted(units) for m in masks)
    tok=Tokenizer.from_file(str(f.p.DATA/'tokenizer.json'))
    nouns=meta['words'][:8]
    food=meta['ids'][:8]
    cited=['pickle','fig','tomato','potato','cucumber']
    produce=[tok.token_to_id('Ġ'+w) for w in cited]
    assert all(produce) and set(food).isdisjoint(produce)
    groups=[food,produce]
    codes=food+produce
    hrows, urows, labels, prose, whole=[],[],[],[],[]
    tasks=[]
    for i in range(1,5):
        flags=[]
        task_names=[]
        modes=[]
        flat=[]
        for row in map(json.loads,(f.p.DATA/f'val_{i}.jsonl').open()):
            text=row['text']
            enc=tok.encode(text)
            flat.extend(enc.ids+[f.loader.EOS])
            task_names.extend([row.get('task',row['mode'])]*row['tokens'])
            modes.extend([row['mode']=='lm']*row['tokens'])
            flags.extend([end==len(text) or not text[end].isalnum() for _,end in enc.offsets]+[False])
        cursor=0
        for x,y in f.loader.batches(i,'val',batch_size=24,context=128):
            x,y=torch.from_numpy(x),torch.from_numpy(y)
            valid=y!=f.loader.IGNORE
            gold=y[valid]
            assert gold.tolist()==flat[cursor:cursor+len(gold)]
            keep=torch.isin(gold,torch.tensor(codes))
            if keep.any():
                h,_,_,_,u,_=net.encode(x)[1][-1]
                hrows.append(h[valid][keep])
                urows.append(u[valid][keep])
                labels.append(gold[keep])
                prose.append(torch.tensor(modes[cursor:cursor+len(gold)])[keep])
                tasks.extend(task_names[cursor+j] for j in keep.nonzero().flatten().tolist())
                whole.append(torch.tensor(flags[cursor:cursor+len(gold)])[keep])
            cursor+=len(gold)
        assert cursor==len(flat)
    h,u,y,lm,complete=map(torch.cat,(hrows,urows,labels,prose,whole))
    down=net.layers[-1].down
    masked=h.clone()
    masked[:,units]=0
    v=margins(net,u+h@down,u+masked@down,y,groups)
    active=h[:,units].gt(0).any(1)
    rows={}
    for name,group in zip(('original','cited'),groups):
        use=torch.isin(y,torch.tensor(group))
        rows[name]=dict(total=int(use.sum()),active=int(active[use].sum()),
                        active_tasks=dict(Counter(t for t,a in zip(tasks,(use&active).tolist(),strict=True) if a)),
                        prose=int(lm[use].sum()),prose_active=int((active[use]&lm[use]).sum()),
                        average=f.noun_means(v,y,group).mean(0).tolist(),
                        whole_words=f.noun_means(v[complete],y[complete],group).mean(0).tolist()
                        if set(group).issubset(y[complete].tolist()) else None)
    directions=(down[units]*net.norm.weight)@net.read
    alignment={str(k):[tok.id_to_token(int(t)) for t in scores.topk(12).indices]
               for k,scores in zip([*units,'sum'],[*directions,directions.sum(0)])}
    summary=dict(checkpoint=rec['sha256'],units=units,words=[nouns,cited],alignment=alignment,
                 metrics=['gold log-probability gain in nats','original set gain in pp','cited set gain in pp'],
                 convention='intact minus ablated, three metrics with normal and then three with fixed clean RMS denominator',
                 cohorts=rows,per_token={w:dict(n=int((y==i).sum()),whole=int(((y==i)&complete).sum()),
                  delta=v[y==i].double().mean(0).tolist()) for w,i in zip(nouns+cited,codes)},
                 coverage=coverage(s.validate_v2(),meta))
    print(rows,alignment)
    for split,tab in summary['coverage'].items():
        print(split,tab['tokens'],tab['documents'],[sum(z['hits']>=k for z in tab['words'].values()) for k in (1,32)],
              sum(z['docs']>=5 for z in tab['words'].values()))
    Path(__file__).with_name('food.json').write_text(json.dumps(summary,allow_nan=False,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run()
