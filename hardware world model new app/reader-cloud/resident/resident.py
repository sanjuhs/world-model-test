"""Bound a flash-loaded in-player weight store on the unchanged reply timelines."""
from pathlib import Path
import sys
import numpy as np

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'integration'))
import balance as B

REMOVED=('storage_idle','wake','read','switching','analog_floor','forward_phase','endpoint')
KEPT=('draft','attention','KV','broadcast','local_dynamic','local_idle','activation','buffers','ring','common')
FIRST=(0,.1,.5,1,5)  # assumed input joules for one complete load
RATES=(100,150)
COUNT=4096
NEED=4056   # ceil(0.99 * 4096)
TOKENS=512

def replay(r,mode):
    t,e,n,c=B.integrate(r,mode=mode,pattern='encoded',details=True)
    assert set(c)==set(KEPT)|set(REMOVED) and len(t)==COUNT
    player=sum(c[k] for k in KEPT)
    removed=sum(c[k] for k in REMOVED)
    np.testing.assert_allclose(e*B.ETA,player+removed,rtol=1e-12)
    shape=B.pick(B.ROM/'capacity.csv',**B.ref(r),packing='dense')
    read=int(shape['read_B'])
    assert read==16*((int(shape['trios'])*3*2193+15)//16)*int(r['groups'])
    # mJ per Gbit is pJ per bit. Joules loaded are upstream of conversion.
    gbits=n*read*8e-9
    return t,e,player,gbits,shape

def target(t,room,gbits,rate):
    limit=TOKENS*1000/rate
    timely=t<=limit
    feasible=timely&(room>0)
    cap=room/gbits
    # The largest strict upper bound enabling >=99% of ALL trials, with
    # deadline misses counted as failures. No slack is spent slowing a reply.
    q=np.sort(cap[timely])[-NEED] if timely.sum()>=NEED else None
    need=gbits*125/limit
    return dict(deadline_tps=rate,mean_time_ok=int(t.mean()<=limit),
                count=len(t),timely=int(timely.sum()),joint_free=int(feasible.sum()),
                joint_025=int((timely&(room>.025*gbits)).sum()),
                joint_050=int((timely&(room>.05*gbits)).sum()),
                joint_100=int((timely&(room>.1*gbits)).sum()),
                joint_99_limit_pJ_bit=q if q is not None and q>0 else None,
                min_timely_limit_pJ_bit=cap[timely].min() if timely.any() else None,
                mean_deadline_GBs=need.mean(),p99_deadline_GBs=np.quantile(need,.99),
                max_deadline_GBs=need.max(),mean_load_slack_s=(limit-t.mean())*.001)

def results():
    budgets,deadlines,loads=[],[],[]
    for r in B.cases():
        for mode in ('random','quantized'):
            key=dict(**B.ref(r),mode=mode)
            t,e,player,bits,shape=replay(r,mode)
            rail=B.ETA*t-player
            input_W=player.sum()/t.sum()/B.ETA
            budgets.append(dict(**key,stored_GB=int(shape['stored_B'])*1e-9,
                read_GB=int(shape['read_B'])*1e-9,
                mean_tps=TOKENS*1000/t.mean(),p05_tps=np.quantile(TOKENS*1000/t,.05),
                mean_GBs=bits.sum()/t.sum()*125,p99_GBs=np.quantile(bits/t,.99)*125,
                peak_issue_GBs=int(shape['peak_issue_GBs']),train_GBs=float(shape['train_issue_GBs']),
                mean_TB_reply=bits.mean()/8000,previous_input_W=e.sum()/t.sum(),
                free_store_input_W=input_W,room_input_mW=1000*(1-input_W),
                room_rail_mW=1000*rail.sum()/t.sum(),max_pJ_bit=rail.sum()/bits.sum(),
                max_load_J_free=rail.mean()/(1000*B.ETA)))
            for joules in FIRST:
                room=rail-1000*joules*B.ETA
                base=dict(**key,load_input_J=joules,load_mJ_token=1000*joules/TOKENS,
                          free_store_input_W=input_W+1000*joules/t.mean(),
                          max_pJ_bit=room.sum()/bits.sum())
                for rate in RATES:
                    d=target(t,room,bits,rate)
                    if not joules:
                        deadlines.append(dict(**key,**d))
                    base['joint_free_'+str(rate)]=d['joint_free']
                    base['joint_050_'+str(rate)]=d['joint_050']
                    base['joint_99_limit_'+str(rate)]=d['joint_99_limit_pJ_bit']
                loads.append(base)
    return dict(budget=budgets,deadline=deadlines,load=loads)

if __name__=='__main__':
    for name,records in results().items():
        B.save(D/(name+'.csv'),records)
