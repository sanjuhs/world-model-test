"""Striping, local activation replay and break-even costs for three positions."""
from itertools import product
from pathlib import Path
from math import ceil
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from gate import schedule
from challenge import stress
from system import save

def geometry(model,g):
    layers,w,f={8:(32,4096,14336),14:(48,5120,13824)}[model]
    shapes=[(w+2048,w),(w,w),(2*f,w),(w,f)]
    left=model*10**9-layers*sum(r*c for r,c in shapes)
    # 24 rows per 64 columns, 8 such tiles per group per trio.
    # Project the residual count onto a final output matrix, zero-fill last row.
    dims=shapes*layers+[(ceil(left/w),w)]
    trios=sum(ceil(ceil(r/24)*(c//64)/(8*g)) for r,c in dims)
    padded=trios*g*3*4096
    capacity=3*max(c for r,c in dims)
    source=3*sum(c for r,c in dims)*8
    replay=trios*g*128*96
    assert replay==padded and all(c%64==0 for r,c in dims)
    return dict(trios=trios,padded_B=padded/1e9,group_B=capacity,player_B=capacity*g,
                vector_Mbit=source/1e6,fill_Gbit=source*g/1e9,
                grouped_Gbit=replay/1e9,port_Gbit=3*replay/1e9,
                port_to_fill=3*replay/(source*g),peak_read_GBs_group=96/8/6)

def baseline(model,g,sync):
    t,e,n=stress(model=model,g=g,burst=True,folds=4,util=.70,draft_sync=sync,return_trials=True)
    b=geometry(model,g)
    s=schedule(model,g)
    # Aligned baseline, including dynamic computation, link, storage,
    # capacity and full fixed costs during the extra issue time.
    pad=b['padded_B']-model
    dt=n*s['weight_ms']*pad/model
    elapsed=t+dt
    dyn=pad*(3*.2+4.25*(137*.07+138*.08)/136)
    base=.1+model*4.25*137/136/8*5/1024+.0016*g
    mJ=e+(dyn*n+dt*base+elapsed*pad*4.25*137/136/8*5/1024)/.9
    return b,elapsed,mJ,n

def evaluate(model,g,sync):
    b,elapsed,mJ,n=baseline(model,g,sync)
    ok=elapsed<=5120
    # Find the largest incremental pJ/read bit consistent with mean 1 W.
    # A separate write charge applies only when the local buffer is excluded
    # from the multicast allowance. Never add a second x register fee.
    for delivery,write in product(('shared','independent'),(0.,.10)):
        bits=b['grouped_Gbit'] if delivery=='shared' else b['port_Gbit']
        fill=b['fill_Gbit']*write
        room=((elapsed.sum()-mJ.sum())*.9/n.sum()-fill)/bits
        for read in (0.,.05,.10,.15,.30,.50):
            extra=fill+bits*read
            revised=mJ+n*extra/.90
            yield dict(model_B=model,groups=g,sync=sync,delivery=delivery,write_pJ=write,
                       read_pJ=read,ceiling_read_pJ=room,incremental_mJ_pass=extra,
                       aggregate_tps=512000/elapsed.mean(),input_W=revised.sum()/elapsed.sum(),
                       mJ_token=revised.mean()/512,joint100=int((ok&(revised<elapsed)).sum()),
                       **b)

def sweep():
    for m,g in [(8,48),(8,52),(8,64),(14,96)]:
        for sync in ('serial','fused'):
            yield from evaluate(m,g,sync)

if __name__=='__main__':
    save(HERE/'price.csv',list(sweep()))
