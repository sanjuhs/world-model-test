"""Compute prespecified paired comparisons and comprehension checks for Phase 1."""
import json
import math
from statistics import mean, median

import numpy as np
import torch

from . import phase1_train as t, phase1_score as score

SEMI,RELU,GELU=t.KINDS
NAMES={SEMI:'Semi',RELU:'Signed ReLU',GELU:'Transformer'}
LANG=('all','prose','exercises',*score.PROSE,'grounded','math','social','comprehension')
PAIRS=((SEMI,RELU),(RELU,GELU),(SEMI,GELU))


def document_interval(a,b,iterations=10000):
    """Resample matched documents jointly across arms and seeds. Weight loss by token."""
    base=[d[:3] for d in a[0]]
    if len(a)!=len(b) or not base or any([d[:3] for d in docs]!=base for docs in a+b):
        raise ValueError('Mismatched document order')
    n=np.array([d[2] for d in base])
    if np.any(n<=0):
        raise ValueError('Empty document')
    def losses(cohort):
        return np.array([[d[3] for d in docs] for docs in cohort]).mean(0)
    delta=losses(a)-losses(b)
    rng=np.random.default_rng(721055)
    draws=[]
    for start in range(0,iterations,250):
        sample=rng.integers(len(base),size=(min(250,iterations-start),len(base)))
        draws.extend(delta[sample].sum(1)/n[sample].sum(1))
    return dict(estimate=float(delta.sum()/n.sum()),ci=np.quantile(draws,[.025,.975]).tolist(),
                draws=iterations,documents=len(base))


def triggers(deltas,interval):
    return len(deltas)==3 and all(x<0 for x in deltas) and interval['ci'][1]<0


def comprehension(current,previous):
    if set(current)!=set(t.SEEDS) or set(previous)!=set(current):
        raise ValueError('Incomplete cohorts')
    deltas={}
    for seed in t.SEEDS:
        q,r=current[seed],previous[seed]
        deltas[str(seed)]=dict(families=q['families']-r['families'],v1_pairs=q['v1_pairs']-r['v1_pairs'])
    return dict(deltas=deltas,passed=all(d['families']>0 and d['v1_pairs']>0 for d in deltas.values()))


def contrast(data,left,right):
    a,b=([data[k,s] for s in t.SEEDS] for k in (left,right))
    ds={m:[x['language'][m]['ce']-y['language'][m]['ce'] for x,y in zip(a,b)] for m in LANG}
    interval=document_interval([r['documents'] for r in a],[r['documents'] for r in b])
    if not math.isclose(mean(ds['prose']),interval['estimate'],abs_tol=1e-9):
        raise ValueError('Mismatched document and token differences')
    return dict(left=left,right=right,paired_ce=ds,mean_ce={k:mean(v) for k,v in ds.items()},
                relative_ppl={k:math.expm1(mean(v)) for k,v in ds.items()},
                interval=interval,clear=triggers(ds['prose'],interval))


def compact(row):
    q=row['qa']['all']
    h=row['health']
    return dict(kind=row['spec']['kind'],seed=row['spec']['seed'],sha256=row['sha256'],
                ppl={k:row['language'][k]['ppl'] for k in LANG},
                top1=row['language']['all']['accuracy'],prose_top1=row['language']['prose']['accuracy'],
                exact=q['exact_hits'],choice=q['hits'],choice_families=q['whole_hits'],
                families=q['whole_exact_hits'],v2_pairs=row['swaps']['exact_pairs'],
                v2_choice_pairs=row['swaps']['choice_pairs'],contrast=q['contrast'],
                blind=q['question_exact'],answer_ce=row['answer_ce'],
                v1_pairs=row['v1_swaps']['both_correct'],shuffled=row['v1_shuffled'],
                health=h,median_vo=median(h['vo_ranks'][1:]),samples=row['samples'])


def reference(kind,seed):
    cell=kind,seed,'log1p_init',0.
    r=json.loads(score.prior.path(cell).read_text())
    score.prior.validate(r,cell)
    return dict(seed=seed,v1_pairs=r['passage']['assignments']['both_correct'],
                families=r['v2']['qa']['all']['whole_exact_hits'],exact=r['v2']['qa']['all']['exact_hits'],
                prose=r['v2']['language']['prose']['ppl'])


def matched(records):
    if set(records)!={(k,i) for k in t.KINDS for i in t.SEEDS}:
        raise ValueError('Missing primary cells')
    schedules={tuple((x['step'],x['targets'],x['lr']) for x in r['history']) for r in records.values()}
    if len(schedules)!=1 or len({r['sha256'] for r in records.values()})!=9:
        raise ValueError('Training schedule or weights mismatch')
    for seed in t.SEEDS:
        a,b,c=(records[k,seed] for k in t.KINDS)
        if a['initial']==b['initial'] or b['initial']!=c['initial'] or len({x['common'] for x in (a,b,c)})!=1:
            raise ValueError('Unmatched initialization')


def assemble():
    data={}
    records={}
    for seed in t.SEEDS:
        for kind in t.KINDS:
            cell=kind,seed
            _,rec=t.load(*cell)
            row=json.loads((score.OUT/t.path(*cell).with_suffix('.json').name).read_text())
            score.check(row,rec)
            records[cell]=rec
            data[cell]=row
    matched(records)
    rows=[compact(r) for r in data.values()]
    contrasts=[contrast(data,*pair) for pair in PAIRS]
    refs,change,means={},{},{}
    for k in t.KINDS:
        group={r['seed']:r for r in rows if r['kind']==k}
        means[k]=dict(ppl={m:math.exp(mean(data[k,s]['language'][m]['ce'] for s in t.SEEDS)) for m in LANG},
                      top1=mean(r['top1'] for r in group.values()),
                      answer_ce=mean(r['answer_ce'] for r in group.values()))
        if k in score.prior.A:
            baseline={s:reference(k,s) for s in t.SEEDS}
            refs[k]=list(baseline.values())
            change[k]=comprehension(group,baseline)
    return dict(rows=rows,means=means,contrasts=contrasts,reference=refs,comprehension=change,
                run_init_control=contrasts[0]['clear'],targets=t.TARGETS,steps=t.STEPS)


if __name__=='__main__':
    torch.set_num_threads(1)
    result=assemble()
    t.p.write_json(t.ROOT/'language.json',result)
    print('Conditional initialization control triggered:',result['run_init_control'])
    print('Screen for review',result['comprehension'])
