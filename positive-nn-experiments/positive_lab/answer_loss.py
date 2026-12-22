"""Matched continuations of completed v1 models. No test split, and no writes to parent runs."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
import torch
from torch.nn import functional as F
from . import progression as p, qa_exam as qa, final_exam as fe
from curriculum import loader

OUTPUT=p.RUNS/'answer_loss'
SEEDS=(101,202,303)
KINDS=('signed','A','B','C','tied_B','tied_signed')
MODES=('whole','answer')
SIZE=6144


def filename(kind,seed):
    tag='tied64' if kind.startswith('tied_') else 'growing64'
    return p.RUNS/tag/f'{kind}_{seed}_s4.pt'


def pack(jobs):
    full=[torch.tensor(prefix+target[:-1]) for _,_,prefix,target in jobs]
    gold=[torch.tensor(prefix[1:]+target) for _,_,prefix,target in jobs]
    response=[torch.tensor([False]*(len(prefix)-1)+[True]*len(target)) for _,_,prefix,target in jobs]
    padded=torch.nn.utils.rnn.pad_sequence
    return (padded(full,batch_first=True,padding_value=loader.PAD),
            padded(gold,batch_first=True,padding_value=loader.IGNORE),
            padded(response,batch_first=True,padding_value=False))


def selection(manifest):
    # Reservoir sampling avoids retaining the whole corpus in memory.
    rng=random.Random(9327)
    counts=[0]*4
    pool=[[] for _ in range(4)]
    for row in qa.records('train',manifest):
        stage=row['stage']-1
        counts[stage]+=1
        if len(pool[stage])<SIZE:
            pool[stage].append(row)
        else:
            j=rng.randrange(counts[stage])
            if j<SIZE:
                pool[stage][j]=row
    rows=[r for block in pool for r in block]
    assert len(rows)==len(set(x['id'] for x in rows))==SIZE*4
    assert all(r['split']=='train' and r['mode']=='qa' for r in rows)
    # The same byte-for-byte QA encoding as the independent v1 evaluator.
    _,jobs=qa.prepare(rows)
    batches=[jobs[i:i+24] for i in range(0,len(jobs),24)]
    assert len(batches)==1024
    rng.shuffle(batches)
    ids=[rows[j[0]]['id'] for batch in batches for j in batch]
    stream=[pack(batch) for batch in batches]
    info=dict(examples=len(rows),steps=len(stream),per_stage=SIZE,
              sample_order=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
              tokens=sum(int((y!=loader.IGNORE).sum()) for x,y,answer in stream),
              answers=sum(int(answer.sum()) for x,y,answer in stream))
    assert info['tokens']==sum(r['tokens'] for r in rows)
    return stream,info


def continuation(net,batches,mode,deadline):
    assert mode in MODES
    opt=torch.optim.AdamW(net.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
    n=len(batches)
    start=time.monotonic()
    log=[]
    count=0
    for i,(x,y,answer) in enumerate(batches,1):
        if i%10==1 and time.time()>=deadline:
            raise TimeoutError('Study deadline')
        net.train()
        lr=.001*min(1.,i/50)*(.1+.9*(1+math.cos(math.pi*max(0,i-50)/max(1,n-50)))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        valid=y!=loader.IGNORE
        used=valid if mode=='whole' else answer
        states,tr=net.encode(x)
        logits=net.logits(states[-1][used])
        loss=F.cross_entropy(logits,y[used])
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        net.constrain()
        net.step_threshold(tr,valid)
        count+=int(used.sum())
        if i==1 or i%128==0:
            log.append(dict(step=i,loss=loss.item(),grad=grad.item(),seconds=time.monotonic()-start))
    return dict(steps=n,supervised=count,history=log,duration=time.monotonic()-start)


def measure(net,rows,prepared,validation):
    net.eval()
    valid=p.evaluate(net,validation)
    results=qa.predict(net,prepared)
    final=valid['layers'][-1]
    return dict(scores=qa.summarize(rows,results),correct=[r['id'] for r,b in zip(rows,results) if b],
                prose_ce=final['prose_ce'],all_ce=final['ce'],
                silent=sum(l['silent'] for l in valid['layers']),units=sum(l['units'] for l in valid['layers']))


def load(kind,seed,manifest,signature):
    path=filename(kind,seed)
    return fe.complete(path,manifest,signature,primary=not kind.startswith('tied_'))


def job(kind,seed,manifest,sig,stream,info,rows,prepared,val,deadline,source):
    parent=filename(kind,seed)
    key=fe.sha(parent)
    stem=OUTPUT/f'{kind}_{seed}'
    path=stem.with_suffix('.json')
    if path.exists():
        rec=json.loads(path.read_text())
        assert rec['parent_sha256']==key and rec['sources']==source and rec['training']==info
        assert all(fe.sha(OUTPUT/f'{stem.name}_{m}.pt')==rec[m]['sha256'] for m in MODES)
        return rec
    print('begin',kind,seed,flush=True)
    net,meta=load(kind,seed,manifest,sig)
    record=dict(kind=kind,seed=seed,training=info,parent_sha256=key,sources=source,
                original=measure(net,rows,prepared,val))
    for mode in MODES:
        net,meta=load(kind,seed,manifest,sig)
        assert key==meta['checkpoint_sha256']
        history=continuation(net,stream,mode,deadline)
        assert history['supervised']==info['tokens' if mode=='whole' else 'answers']
        dest=OUTPUT/f'{stem.name}_{mode}.pt'
        tmp=dest.with_suffix('.part')
        torch.save(dict(kind=kind,seed=seed,width=64,depth=8,weights=net.state_dict(),
                        parent_sha256=key,mode=mode),tmp)
        tmp.replace(dest)
        result=measure(net,rows,prepared,val)
        record[mode]=dict(**result,training=history,sha256=fe.sha(dest))
        print(kind,seed,mode,result['scores']['all'],'prose CE',result['prose_ce'],flush=True)
    p.write_json(path,record)
    return record


def report(records):
    info=records[0]['training']
    rows=['# Does changing the loss improve answers?', '',
          f"Exploratory continuation using {info['examples']:,} existing training questions and {info['tokens']:,} input positions. Whole-sequence training supervises every position. Answer-only training supervises {info['answers']:,} positions. Each uses the same batches and 1,024 updates. These are **validation** results from a follow-up experiment. Original pretraining checkpoints are preserved.",'',
          'A group passes only when every related answer is correct. Exact answers include punctuation and the stop token. Prose loss is measured on the same fourth-stage validation stories in nats per token, with smaller values better. Each cell averages the completed seeds. Only fully matched three-way comparisons enter this table.','',
          '| Model | Seeds | Condition | Exact / 3,088 | Complete groups / 189 | Prose loss | Silent units |',
          '|---|---:|---|---:|---:|---:|---:|']
    avg=statistics.mean
    for kind in KINDS:
        group=[rec for rec in records if rec['kind']==kind]
        if not group:
            continue
        for mode in ('original',*MODES):
            g=[rec[mode] for rec in group]
            a=avg(x['scores']['all']['exact'] for x in g)
            b=avg(x['scores']['all']['group_exact'] for x in g)
            c=avg(x['prose_ce'] for x in g)
            d=avg(x['silent']/x['units'] for x in g)
            rows.append(f'| {kind} | {len(g)} | {mode} | {a:.2%} | {b:.2%} | {c:.4f} | {d:.2%} |')
    rows+=['','## Paired differences for each initialization','',
           'Each change is answer-only minus whole-sequence continuation. A positive accuracy change favors answer-only training. A positive prose loss change indicates worse prediction of story text.', '',
           '| Model | Seed | Exact change, pp | Whole groups gained | Prose loss change |','|---|---:|---:|---:|---:|']
    for rec in records:
        aw,wh=rec['answer'],rec['whole']
        a=aw['scores']['all']
        w=wh['scores']['all']
        rows.append(f"| [{rec['kind']}]({rec['kind']}_{rec['seed']}.json) | {rec['seed']} | {100*(a['exact']-w['exact']):+.2f} | {a['group_hits']-w['group_hits']:+d} | {aw['prose_ce']-wh['prose_ce']:+.4f} |")
    rows+=['','[Design](../../ANSWER_LOSS.md) · [Code](../../answer_loss.py)','']
    tmp=OUTPUT/'README.pending'
    tmp.write_text('\n'.join(rows))
    tmp.replace(OUTPUT/'README.md')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--deadline',type=int,required=True)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    with (OUTPUT/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=loader.DATA/'manifest.json'
        manifest=json.loads(path.read_text())
        sig=fe.sha(path)
        hashes=qa.inputs(manifest,sig,'val')
        source={**hashes['source_sha256'],'manifest.json':sig}
        for k in ('answer_loss.py','tied_lm.py','ANSWER_LOSS.md'):
            source[k]=fe.sha(p.ROOT/k)
        for s in range(1,5):
            name=f'train_{s}.bin'
            assert fe.sha(loader.DATA/name)==manifest['sha256'][name]
        stream,info=selection(manifest)
        rows=list(qa.records('val',manifest))
        prepared=qa.prepare(rows)
        val=p.dataset(4,'val')
        print('data',info,flush=True)
        results=[]
        for seed in SEEDS:
            for kind in KINDS:
                path=filename(kind,seed)
                while not (path.exists() and path.with_suffix('.json').exists()):
                    if time.time()>=args.deadline:
                        return
                    time.sleep(30)
                if time.time()>=args.deadline:
                    return
                rec=job(kind,seed,manifest,sig,stream,info,rows,prepared,val,args.deadline,source)
                results.append(rec)
                report(results)
        print('All continuations complete',flush=True)


if __name__=='__main__':
    main()
