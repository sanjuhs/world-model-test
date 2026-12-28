"""Reprice only the loaded 55 nm digital RX during actual clocked intervals."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'direct'))
from estimate import player
from account import account,CASES,workload,NET,ETA,pick,scalar,save

def cost(build,mode,period):
    a=pick(HERE/'power.csv',build=build,corner='tt',load_fF=100,mode=mode,period=period)
    return scalar(a)

def change(m,g,period,mode,design,direct):
    timing=[pick(HERE/'timing.csv',build=design,corner=c,load_fF=100) for c in ('tt','ss','ff')]
    ok=all(int(x['timing_ok']) and .2<=float(x['min_arrival_ns']) and
           float(x['max_arrival_ns'])<=1.05 and float(x['max_slew_ns'])<=.25 for x in timing)
    if direct:
        r=player(m,g,period,mode)
        t=1000/r['paced_tps']
        n=int(pick(HERE.parent/'direct/route/passes.csv',model_B=m,groups=g,period=period,positions=1)['trios'])
        enabled=t
        old=r['input_W']
        rate=r['paced_tps']
    else:
        assert period==196
        times,e,reps,_=account(m,g,mode,return_trials=True)
        _,att,draft,_,_,_=workload(m,g,.85)
        t=times.mean()
        enabled=t-att.mean()-draft.mean()
        r=pick(NET/'passes.csv',model_B=m,groups=g,layout='original' if g==72 else 'ordered',
               direction=-1 if g==72 else 1,period=period,latency=1,offset=196,banked=1)
        n=int(r['trios'])*reps.mean()
        old=e.mean()/t/ETA
        rate=512000/t
    def power_units(name):
        return pick(HERE/'power.csv',build=name,corner='tt',load_fF=100,mode='quiet',period=138)
    def breakdown(name):
        row=power_units(name)
        idle=scalar(row)
        leakage=scalar(row,'leakage_mW')
        variable=np.interp(period,[138,196],[(cost(name,mode,p)-idle)*6e-6*p for p in (138,196)])
        running=n*period*6e-6
        assert running<=enabled<=t
        return np.array([n*variable+running*idle,(enabled-running)*idle,(t-enabled)*leakage])*g/t/ETA
    v=breakdown(design)-breakdown('hbase')
    new=old+v.sum()*.001
    return dict(model_B=m,groups=g,positions=1 if direct else 3,period=period,mode=mode,build=design,
                endpoint_and_latest_screen=int(ok),preferred=int(all(int(x['fits_920ps']) for x in timing)),
                elapsed_ms=t,enabled_fraction=enabled/t,issue_fraction=n*period*6e-6/t,
                issue_delta_mW=v[0],idle_delta_mW=v[1],sleep_delta_mW=v[2],saved_mW=-v.sum(),
                tps=rate,prior_input_W=old,input_W=new)

def sweep():
    for mode in ('random','quantized'):
        for d in ('hbase','hparity8','hboth8','hboth16','hparity16'):
            for m,g in CASES:
                yield change(m,g,196,mode,d,False)
            for m,g,p in [(8,8,138),(8,9,160),(8,12,196),(8,16,196),(14,20,196)]:
                yield change(m,g,p,mode,d,True)
if __name__=='__main__':save(HERE/'system.csv',list(sweep()))
