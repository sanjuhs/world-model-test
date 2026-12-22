"""Matched-token controls. See CONTROLS.md. Does not modify the primary trainer."""
import argparse
from collections import Counter
import hashlib
import json
import random
import time

import torch
from . import progression as p

TAGS=('last64','fixed64','mixed64')
KINDS=('signed','B','C')
SEEDS=(101,202,303)


def balanced(counts,seed=7139):
    """Repartition original batches with exact token sums by swapping full batches."""
    rng=random.Random(seed)
    order=[(s,i) for s,b in enumerate(counts) for i in range(len(b))]
    rng.shuffle(order)
    mass={x: counts[x[0]][x[1]] for x in order}
    parts=[]
    for k,source in enumerate(counts):
        size=len(source)
        part,order=order[:size],order[size:]
        gap=sum(source)-sum(mass[a] for a in part)
        for _ in range(1024):
            if not gap:
                break
            ix={mass[b]:j for j,b in enumerate(order)}
            if not ix:
                raise ArithmeticError('Last bucket has wrong mass')
            small,large=min(ix),max(ix)
            swap=None
            for i,a in enumerate(part):
                want=mass[a]+gap
                if want in ix:
                    swap=i,ix[want]
                    break
            if swap is None:
                # Choose a large move in the correct direction. When the
                # residual is small, use the closest available pair.
                i=(min if gap>0 else max)(range(size),key=lambda n:mass[part[n]])
                j=ix[large if gap>0 else small]
                if abs(mass[order[j]]-mass[part[i]])>=2*abs(gap):
                    best=None
                    for i0,a in enumerate(part):
                        target=mass[a]+gap
                        v=min(ix,key=lambda x:abs(x-target))
                        candidate=(abs(v-target),i0,ix[v])
                        if best is None or candidate<best:
                            best=candidate
                    error,i,j=best
                    if error>=abs(gap):
                        raise ArithmeticError('No progress on target counts')
                swap=i,j
            i,j=swap
            gap-=mass[order[j]]-mass[part[i]]
            part[i],order[j]=order[j],part[i]
        assert len(part)==size and sum(mass[a] for a in part)==sum(source)
        rng.shuffle(part)
        parts.append(part)
    assert not order and Counter(a for part in parts for a in part)==Counter(mass.keys())
    return parts


def schedule(batches):
    counts=[[int((y!=p.IGNORE).sum()) for _,y,_ in d] for d in batches]
    parts=balanced(counts)
    observed=[[sum(counts[s][i] for s,i in row if s==src) for src in range(4)] for row in parts]
    record=dict(source_stage_tokens_by_phase=observed,steps=[len(row) for row in parts],
                index_sha256=hashlib.sha256(json.dumps(parts).encode()).hexdigest(),
                files={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in (p.ROOT/'controls.py',p.ROOT/'CONTROLS.md',p.ROOT/'progression.py',
                                 p.ROOT/'network.py',p.DATA/'manifest.json')})
    out=p.RUNS/'mixed64'
    out.mkdir(exist_ok=True,parents=True)
    path=out/'schedule.json'
    if path.is_file():
        assert json.loads(path.read_text())==record, 'Refusing to mix run settings'
    else:
        p.write_json(path,record)
    return [[batches[s][i] for s,i in row] for row in parts]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',type=int,required=True)
    parser.add_argument('--threads',type=int,default=3)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    batches=[p.dataset(i,'train') for i in range(1,5)]
    mixed=schedule(batches)
    print('Balanced', (p.RUNS/'mixed64'/'schedule.json').read_text(),flush=True)
    if args.plan_only:
        return
    val=[p.dataset(i,'val') for i in range(1,5)]
    for seed in SEEDS:
        for tag in TAGS:
            settings=argparse.Namespace(kinds=list(KINDS),seeds=[seed],stages=4,limit=None,
                width=64,fixed_depth=8 if tag=='fixed64' else 0,threads=args.threads,batch=24,
                lr=.003,final_only=tag=='last64',tag=tag,deadline=args.deadline)
            for idx,data in enumerate(mixed if tag=='mixed64' else batches):
                for kind in KINDS:
                    if time.time()>=args.deadline:
                        return
                    p.train_one(settings,kind,seed,idx+1,data,val[idx],p.RUNS/tag)
    print('Control queue complete',flush=True)


if __name__=='__main__':
    main()
