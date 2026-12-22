"""Frozen Phase 1 scoring. Only v2 wave-one training and v1/v2 validation enter."""
import argparse
from collections import defaultdict
import fcntl
from functools import lru_cache
from itertools import islice
import json
import math
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
import torch

from curriculum import loader
from . import phase05_score as prior, phase1_train as train, examiner

OUT=train.ROOT/'scores'
PROSE=('stories','dialogue','creative')
PROMPTS=('Once upon a time',
         'Betty hid the sugar in a box. Her brother looked under the bed. Then he',
         '"Where is my ball?" asked Tom.', 'The red dog ran into the kitchen.')
QA=prior.qa


def signature():
    return dict(prior.signature(),**{p.name:train.digest(p) for p in
                (Path(__file__),Path(train.__file__),train.p.ROOT/'PHASE1.md')})


@lru_cache(None)
def validation():
    """Track record identity across overlapping windows. No duplicate scores."""
    prior.validate_v2()
    entries=[]
    buckets=defaultdict(list)
    for i in range(1,5):
        path=train.DATA/f'val_{i}'
        stream=np.memmap(path.with_suffix('.bin'),dtype='<u2',mode='r')
        cursor=0
        with path.with_suffix('.jsonl').open() as src:
            for row in map(json.loads,src):
                if (row['split'],row['stage'],row['offset'])!=('val',i,cursor):
                    raise ValueError('Wrong validation partition')
                source=row['source']
                uid=len(entries)
                ids=stream[cursor:cursor+row['tokens']]
                cursor+=len(ids)
                entries.append((row['id'],source,len(ids)))
                for x,y in loader.windows(ids,row['mode'],128):
                    buckets[source,len(x)//8].append((x,y,uid))
        if cursor!=len(stream):
            raise ValueError('Validation stream mismatch')
    if len(set(k for k,_,_ in entries))!=len(entries):
        raise ValueError('Duplicate record')
    batches=[]
    for (name,_),group in buckets.items():
        for start in range(0,len(group),24):
            chunk=group[start:start+24]
            x,y=loader._pad([(x,y) for x,y,_ in chunk])
            idx=np.repeat([k for _,_,k in chunk],(y!=loader.IGNORE).sum(1))
            batches.append((torch.from_numpy(x),torch.from_numpy(y),name,torch.from_numpy(idx)))
    baseline=prior.v2_batches()
    if len(batches)!=len(baseline) or any(n!=k or not torch.equal(x,a) or not torch.equal(y,b)
          for (x,y,n,_),(a,b,k) in zip(batches,baseline)):
        raise ValueError('Phase 0.5 transfer windows differ')
    return entries,batches


def calibration():
    for x,y in islice(loader.batches(1,'train',batch_size=24,context=128,data=train.DATA),32):
        yield torch.from_numpy(x),torch.from_numpy(y)


@torch.inference_mode()
def language(net):
    entries,batches=validation()
    means,nt=prior.health.fit_means(net,calibration())
    interventions=[means,{i:v for i,v in means.items() if i>=2}]
    replaced=[0.,0.]
    total=defaultdict(lambda:[0.,0,0])
    grams=torch.zeros(net.dim,net.dim,dtype=torch.float64)
    nll=torch.zeros(len(entries),dtype=torch.float64)
    counts=torch.zeros(len(entries),dtype=torch.long)
    for x,y,source,idx in batches:
        mask=y!=loader.IGNORE
        gold=y[mask]
        state=net.encode(x)[0][-1][mask]
        logits=net.logits(state)
        loss=torch.nn.functional.cross_entropy(logits,gold,reduction='none',label_smoothing=0.).double()
        hits=logits.argmax(1)==gold
        nll.index_add_(0,idx,loss)
        counts.index_add_(0,idx,torch.ones_like(idx))
        for key in ('all',source,'prose' if source in PROSE else 'exercises'):
            prior.add(total[key],loss,hits)
        z=state.double()
        grams+=z.T@z
        for j,fix in enumerate(interventions):
            pred=net.logits(net.encode(x,means=fix)[0][-1][mask])
            replaced[j]+=float(torch.nn.functional.cross_entropy(pred,gold,reduction='none').double().sum())
    if counts.tolist()!=[n for _,_,n in entries] or total['all'][2]!=218669 or total['prose'][2]!=137073:
        raise ValueError('Token accounting')
    docs=[[k,src,n,float(loss)] for (k,src,n),loss in zip(entries,nll) if src in PROSE]
    if len(docs)!=740 or abs(math.fsum(d[3] for d in docs)-total['prose'][0])>1.e-5:
        raise ValueError('Prose accounting')
    delta=[(r-total['all'][0])/total['all'][2] for r in replaced]
    return dict(language={k:prior.divide(v) for k,v in total.items()},documents=docs,
                health=dict(**prior.health.geometry(grams),calibration_targets=nt,
                            vo_ranks=[prior.health.vo_rank(b) for b in net.layers],
                            delta_ce=delta[0],delta_ce_l3=delta[1]))


def pairs(rows):
    """Complete pairs count once for n=2, and six times per four-answer family."""
    totals=defaultdict(int)
    totals.update(exact_pairs=0,choice_pairs=0)
    for r in rows:
        n=len(r['exact'])
        totals['pairs']+=math.comb(n,2)
        totals['exact_pairs']+=math.comb(sum(r['exact']),2)
        totals['choice_pairs']+=math.comb(sum(v==i for i,v in enumerate(r['choice'])),2)
        totals['exact_singletons']+=int(sum(r['exact'])==1)
        totals['switched']+=r['flips']
        totals['two_answer_families' if n==2 else 'four_answer_families']+=1
    return dict(totals)


@torch.inference_mode()
def questions(net):
    _,(families,jobs)=prior.prepared_v2()
    pred=QA.predictions(net,jobs)
    rows=QA.family_scores(families,pred)
    summary=QA.summarize(rows)
    main=summary['all']
    swaps=pairs(rows)
    if (main['n'],main['groups'],swaps['pairs'])!=(636,306,366):
        raise ValueError('Incomplete question families')
    nt=0
    nll=0.
    j=0
    for r in rows:
        n=len(r['ids'])
        for i in range(n):
            nt+=len(jobs[j+i*n+i][1])
            nll-=r['logp'][i][i]
        j+=n*(n+1)
    if nt!=2803 or j!=len(jobs):
        raise ValueError('Unexpected answer target count')
    return dict(qa=summary,swaps=swaps,answer_ce=nll/nt,
                exact_families=[r['family'] for r in rows if all(r['exact'])],
                answer_records=[dict(family=r['family'],source=r['source'],task=r['task'],
                                    ids=r['ids'],exact=r['exact'],choice=r['choice']) for r in rows])


def check(row,rec):
    if (row['sha256']!=rec['sha256'] or row['spec']!=rec['spec'] or row['sources']!=signature()
            or row['language']['prose']['tokens']!=137073 or row['language']['all']['tokens']!=218669
            or len(row['documents'])!=740 or row['qa']['all']['n']!=636
            or row['qa']['all']['whole_exact_hits']!=len(row['exact_families'])
            or row['v1_swaps']['n']!=139 or row['v1_shuffled']['n']!=2909):
        raise ValueError('Invalid or stale score')


@torch.inference_mode()
def evaluate(net,rec):
    sig=signature()
    frozen=train.fingerprint(net)
    result=language(net)
    result.update(questions(net))
    passage=prior.evidence.evaluate(net,prior.prepared_v1())
    samples=[dict(prompt=prompt,generate=True) for prompt in PROMPTS]
    examiner.complete(net,Tokenizer.from_file(str(train.DATA/'tokenizer.json')),samples,48)
    if frozen!=train.fingerprint(net):
        raise ValueError('Evaluation changed model')
    row=dict(**result,samples=samples,sha256=rec['sha256'],spec=rec['spec'],sources=sig,
             v1_swaps=passage['assignments'],v1_shuffled=passage['shuffled']['all'])
    check(row,rec)
    return row


def score(kind,seed):
    path=OUT/train.path(kind,seed).with_suffix('.json').name
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        net,rec=train.load(kind,seed)
        if path.exists():
            row=json.loads(path.read_text())
            check(row,rec)
        else:
            row=evaluate(net,rec)
            train.p.write_json(path,row)
    print(kind,seed,'prose',round(row['language']['prose']['ppl'],3),'exact',
          row['qa']['all']['whole_exact_hits'],'v2 pairs',row['swaps']['exact_pairs'],
          'v1 pairs',row['v1_swaps']['both_correct'],flush=True)


def run(worker,workers,follow):
    if not 0<=worker<workers:
        raise ValueError('Worker')
    OUT.mkdir(exist_ok=True,parents=True)
    prior.health._inputs()
    validation()
    todo=[(k,s) for k in train.KINDS for s in train.SEEDS][worker::workers]
    while todo:
        for cell in list(todo):
            if train.path(*cell).with_suffix('.json').is_file():
                score(*cell)
                todo.remove(cell)
        if todo and follow:
            time.sleep(12)
        else:
            break
    if todo:
        print('Pending',todo)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--worker',type=int,default=0)
    cli.add_argument('--workers',type=int,default=1)
    cli.add_argument('--follow',action='store_true')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(**vars(cli.parse_args()))
