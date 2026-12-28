"""Replace only the local arithmetic, folding, serialization and handoff charges."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'arithmetic'))
from account import account,CASES,ETA,pick,save,scalar,NET

@lru_cache(None)
def inputs(block,mode,profile='local',corner='TT'):
    if block=='stream':
        profile='routed'
    load={'local':{'bridge':45,'fold':30,'packer':30},
          'routed':{'bridge':100,'stream':10,'fold':100,'packer':75}}[profile][block]
    row=pick(HERE/'power.csv',top=block,build=profile,corner=corner,
             method='vcd_clock',mode=mode,load_fF=load)
    assert int(row['STA']) and int(row['screen'])
    return row

@lru_cache(None)
def price(mode,profile='local',corner='TT'):
    parts={}
    for block,count in [('stream',9),('fold',9),('packer',1),('bridge',1)]:
        quiet=inputs(block,'quiet',profile,corner)
        active=inputs(block,'random' if block=='packer' else mode,profile,corner)
        parts[block]=dict(quiet_mW=count*scalar(quiet),leak_mW=count*scalar(quiet,'leakage_mW'),
                          unit_pJ=scalar(active,'increment_pJ_MAC'),area_um2=count*int(active['area_um2']))
    return parts

def unit_table():
    for profile in ('local','routed'):
        for corner in ('TT','SS','FF'):
            for mode in ('quantized','random'):
                blocks=price(mode,profile,corner)
                def total(key):return sum(x[key] for x in blocks.values())
                dynamic=total('unit_pJ')
                idle=total('quiet_mW')
                yield dict(profile=profile,corner=corner,mode=mode,
                           **{block+'_pJ_MAC':r['unit_pJ'] for block,r in blocks.items()},
                           group_cell_um2=total('area_um2'),idle_mW=idle,leak_mW=total('leak_mW'),
                           dynamic_pJ_MAC=dynamic,group_mW_196=idle+dynamic*36864/(6*196),
                           all_in_pJ_MAC_196=dynamic+idle*(6*196)/36864,
                           on_chip_only=1)

@lru_cache(None)
def context(m,g,front,p,kv,sync):
    return account(m,g,front,p=p,kv_bits=kv,draft_policy=sync,return_trials=True)

def estimate(m,g,activity,front='goal',profile='local',clocks='on',p=.85,kv=16,sync='serial',
             corner='TT',trials=False):
    assert front in ('goal',activity)
    assert clocks in ('on','shared','private')
    # Start from the continuous clock version in either case.
    t,e,n,c=context(m,g,front,p,kv,sync)
    layout='original' if g==72 else 'ordered'
    row=pick(NET/'passes.csv',model_B=m,groups=g,layout=layout,direction=-1 if g==72 else 1,
             period=196,latency=1,offset=196,banked=1)
    macs=n*g*int(row['trios'])*36864e-9
    blocks=price(activity,profile,corner)
    if front=='goal':
        # Preserve 1 mW/group for the reader. Free only the 0.60 mW for
        # extra replicas and the entire all-in 0.20 pJ/MAC local allocation.
        removed=c['local']+g*.0006*t
        assert np.allclose(c['local'],macs*.20,rtol=1e-12)
    else:
        removed=sum(c[k] for k in ('math_dynamic','math_idle','fold','packing','bridge'))
    gap=fill=0*t
    if clocks!='on':
        from account import workload,RAM,TT
        _,a,d,_,_,_=workload(m,g,p,kv,1,sync)
        gap=a+d
        fill=n*int(pick(RAM/'ownership/budget.csv',model_B=m,groups=g,corner=TT,mode='ring')['fill_cycles'])*6e-6
    dynamic=idle=0*t
    for k,r in blocks.items():
        stopped=fill if clocks=='shared' and k=='stream' else fill+gap
        idle=idle+g*.001*((t-stopped)*r['quiet_mW']+stopped*r['leak_mW'])
        dynamic=dynamic+macs*r['unit_pJ']
    rest=e-removed
    full=rest+dynamic+idle
    if trials:return t,full,n
    def W(vals):return vals.sum()/t.sum()/ETA
    return dict(model_B=m,groups=g,activity=activity,front=front,profile=profile,clocks=clocks,
                corner=corner,p=p,kv_bits=kv,draft_policy=sync,tps=512000/t.mean(),
                p05_tps=np.quantile(512000/t,.05),prior_W=W(e),replaced_W=W(removed),other_W=W(rest),
                dynamic_W=W(dynamic),idle_W=W(idle),input_W=W(full),mJ_token=full.mean()/512/ETA,
                all_in_pJ_MAC=(dynamic+idle).sum()/macs.sum(),
                max_all_in_pJ_MAC=(t.sum()*ETA-rest.sum())/macs.sum(),
                max_increment_pJ_MAC=(t.sum()*ETA-rest.sum()-idle.sum())/macs.sum(),
                headroom_mW=1000*(1-W(full)),both100=int(((t<=5120)&(full<t*ETA)).sum()),
                both150=int(((t<=512000/150)&(full<t*ETA)).sum()))

def sweep():
    for m,g in CASES:
        for a in ('quantized','random'):
            for f in ('goal',a):
                for clocks in ('on','shared','private'):
                    yield estimate(m,g,a,f,clocks=clocks)
                yield estimate(m,g,a,f,profile='routed')
                for corner in ('SS','FF'):
                    yield estimate(m,g,a,f,corner=corner)
                for kv,sync in ((9,'serial'),(9,'fused'),(16,'fused')):
                    yield estimate(m,g,a,f,kv=kv,sync=sync)
                for p in (.5,.7,.9,1.):
                    yield estimate(m,g,a,f,p=p)

if __name__=='__main__':
    save(HERE/'cluster.csv',list(unit_table()))
    save(HERE/'player.csv',list(sweep()))
