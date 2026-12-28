"""Falsifiable energy requirements at fixed rate, ignoring no missed deadlines."""
from system_cost import scenario,anchor,CASES,ETA,engine,fold,HERE,save
import numpy as np
from math import ceil

def minimum(m,rate,mode):
    # One full evaluation per emitted token, no rejection, no padding,
    # no attention, no stored bits moved. This is a screen specific to
    # the given trace-derived prices, not a universal CMOS limit.
    dot=float(engine(mode)['increment_pJ_MAC'])
    local=float(fold(mode)['incremental_pJ_MAC'])
    return dict(model_B=m,rate=rate,mode=mode,scaled_pJ=dot,local_pJ=local,
                dot_only_W=m*rate*dot*1e-3/ETA,
                dot_and_fold_W=m*rate*(dot+local)*1e-3/ETA,
                all_in_pJ_per_weight=1000*ETA/(m*rate))

def floor_sweep():
    for m in (8,14):
        for r in (10,100,150):
            for a in ('quantized','random'):
                yield minimum(m,r,a)

def limits(m,g,layout,rate):
    # Grant deadline pacing and keep background on. Compute the
    # allowable common price fraction for the three unknown components.
    t,rail,n,bg=scenario(m,g,layout,trials=True)
    b=anchor(m,g,'goal','goal')[0]
    size=b['padded_B']
    rom=size*4.25*137/136
    raw=size*4.25*138/136
    mac=3*size
    bundle=rom*.07+raw*.08+mac*.2
    deadline=512000/rate
    end=np.maximum(deadline,t)
    ready=t<=deadline
    new=rail+bg*(end-t)
    room=(ETA*end-new)/n
    threshold=1+room/bundle
    score=np.where(ready,threshold,-np.inf)
    need=ceil(.95*len(n))
    kth=np.sort(score)[-need]
    # Strictly less than each threshold is required for <1 W.
    count=lambda f:int((score>f).sum())
    diff=(ETA*end-new).sum()/n.sum()
    crit=round(float(kth),10) if np.isfinite(kth) else None
    return dict(model_B=m,groups=g,layout=layout,target=rate,replies=len(n),on_time=int(ready.sum()),
                joint=count(1),joint_90pct=count(.90),joint_80pct=count(.80),joint_70pct=count(.70),
                joint_60pct=count(.60),joint_50pct=count(.50),joint_35pct=count(.35),joint_34pct=count(.34),joint_free=count(0),
                scaled_threshold_95=crit if crit is not None else 'late',
                paced_W=new.sum()/ETA/end.sum(),bundle_rail_mJ=bundle,
                mean_room_mJ_per_pass=diff,mean_threshold=1+diff/bundle,
                ROM_only_pJ_ceiling=.07+diff/rom,raw_only_pJ_ceiling=.08+diff/raw,
                local_only_pJ_ceiling=.20+diff/mac)

def sweep():
    for m,g in CASES:
        for layout in ('ordered','original'):
            for rate in (100,110,120,125,130,140,150,160):
                yield limits(m,g,layout,rate)

if __name__=='__main__':
    save(HERE/'ceilings.csv',list(sweep()))
    save(HERE/'arithmetic.csv',list(floor_sweep()))
