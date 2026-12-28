"""Compare identical verified sequences with a replacement signed W4 x I8 engine."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'reduction/handoff'))
from price_handoff import new,anchor,schedule,basecase,engine,pick,ETA,CASES,save
from system import rows

BUILDS=('tap16','PAIRWIDE','wide')

@lru_cache(None)
def block(kind,activity):
    if kind=='tap16':
        return engine(activity)
    sub={'PAIRWIDE':'grouped','wide':'tree'}[kind]
    key=dict(variant=kind,method='vcd_clock',corner='tt',activity=activity)
    r=pick(HERE/sub/'power.csv',**key)
    assert r['timing_ok']=='1' and r.get('interface_ok','1')=='1'
    if kind=='PAIRWIDE':
        # Replay with broadened input slews. Keep leakage from quiet.
        r={**r,**pick(HERE/sub/'loaded.csv',**key)}
    if kind=='wide':
        r={**r,**pick(HERE/sub/'slew.csv',rx_slew_ps=500,x_slew_ps=300,**key)}
        for c in ('tt','ss','ff'):
            assert pick(HERE/sub/'chain.csv',variant=kind,corner=c,rx_latest_ns=1.5)['passed']=='1'
    return r

@lru_cache(None)
def baseline(m,g,mode,clocks):
    assert clocks in ('on','shared','private')
    t,prev,n=new(m,g,mode,'tap16',100,'full',clocks,return_trials=True)
    b,_,_,_,work,_=anchor(m,g,mode,'tap16')
    s=schedule(m,g)
    gaps=basecase(m,g)[1]-n*(s['weight_ms']*b['padded_B']/m+s['dispatch_ms'])
    fill=n*int(work['fill_cycles'])*6e-6
    parked={'on':0*t,'shared':fill,'private':fill+gaps}[clocks]
    cycles=n*b['trios']*137
    assert np.all(t-parked>=cycles*6e-6)
    return t,prev,n,b,parked

def evaluate(m,g,mode,kind,clocks='on',return_trials=False):
    t,prev,n,b,parked=baseline(m,g,mode,clocks)
    macs=3*b['padded_B']*n
    def price(variant):
        q=block(variant,'quiet')
        a=block(variant,mode)
        active=macs*float(a['increment_pJ_MAC'])
        fixed=.001*9*g*((t-parked)*float(q['total_mW'])+parked*float(q['leakage_mW']))
        return active,fixed
    old_a,old_q=price('tap16')
    dyn,idle=price(kind)
    rest=prev-old_a-old_q
    rail=rest+dyn+idle
    if return_trials:return t,rail,n
    def watts(v):return v.sum()/(ETA*t.sum())
    chips=9*g
    q=block(kind,'quiet')
    a=block(kind,mode)
    return dict(model_B=m,groups=g,activity=mode,engine=kind,clocks=clocks,
                engines=chips,area_mm2=chips*float(q['area_um2'])*1e-6,
                incremental_pJ_MAC=float(a['increment_pJ_MAC']),quiet_mW=float(q['total_mW']),
                proposed_GMAC_s=macs.sum()*1000/t.sum(),mean_passes=n.mean(),
                delta_active_W=watts(dyn-old_a),delta_fixed_W=watts(idle-old_q),
                prior_W=watts(prev),active_W=watts(dyn),engine_base_W=watts(idle),
                other_W=watts(rest),input_W=watts(rail),mJ_token=rail.mean()/ETA/512,
                tps=512000/t.mean(),p05_tps=np.quantile(512000/t,.05),
                on_time_100=int((t<=5120).sum()),on_time_150=int((t<=512000/150).sum()),
                both_100=int(((t<=5120)&(rail<ETA*t)).sum()),
                both_150=int(((t<=512000/150)&(rail<ETA*t)).sum()),
                # Ceiling on the whole engine fleet, if the rest is unchanged.
                engine_budget_pJ_MAC=(ETA*t.sum()-rest.sum())/macs.sum())

def sweep():
    for m,g in CASES:
        for mode in ('quantized','random'):
            for clocks in ('on','shared','private'):
                for kind in BUILDS:
                    yield evaluate(m,g,mode,kind,clocks)

if __name__=='__main__':
    save(HERE/'comparison.csv',list(sweep()))
