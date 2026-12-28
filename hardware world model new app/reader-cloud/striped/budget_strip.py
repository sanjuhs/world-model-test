"""Rebuild the per-token costs with dedicated storage-only read ports. Units are ms and mJ."""
import sys,math
from pathlib import Path
from functools import lru_cache
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'integration'))
from balance import integrate,scenario,replay,ref,ETA,rows,scalar,save,pick
sys.path.insert(0,str(ROOT/'direct'))
from estimate import player as direct

def plan(r):return pick(HERE/'offset_plans.csv',**ref(r))

@lru_cache(None)
def pattern(mode):
    x=[q for q in rows(HERE/'offset_activity.csv') if q['mode']==mode]
    assert len(x)==32
    return sum(int(q['rises']) for q in x)/sum(64*int(q['reads']) for q in x)

def memory(r,mode,topology):
    """mW leakage and mJ event fees per full pass. Read only requested rows."""
    h=pick('overlap/width.csv',temp_C=85,parallel=896,stack=2,virtual_pF=10)
    c=pick(ROOT/'storage-service/limits.csv',corner='TT1P2V85CCTYP')
    z=plan(r)
    active=int(z['active'])
    capacity=int(z['macros'])
    sites=int(z['sites_per_stripe'])
    cells=next(x for x in (128,192,256,1024) if sites<=x)
    tree=pick(HERE/'paths'/(topology+'.csv'),sites=cells)
    assert int(tree['valid']) and int(tree['terminal_fF'])==10
    assert scalar(tree,'ss_slew_ns')<=.4 and scalar(tree,'max_ss_ns')<25
    readbits=int(z['read_B'])*8e-9
    raw=int(z['wire_B'])*8e-9
    assert int(z['wire_B'])==int(z['trios'])*414*16*int(z['groups'])
    # All lanes may keep one bank awake through the entire reply. When
    # changing pages reserve one full serialized handover interval per set,
    # even when some stripes finish early, plus the 60 ns read lookahead.
    standby=(active*scalar(h,'enabled_uW')+(capacity-active)*scalar(h,'sleep_uW'))*.001
    additional=active*(scalar(h,'awake_standby_uW')-scalar(h,'sleep_uW'))*.001
    overlap=sites*(active+8+60)*1e-6
    wake=capacity*scalar(h,'total_wake_pJ')*1e-9+overlap*additional*.001
    internal=readbits*(scalar(c,'dynamic_pJ_read')+scalar(c,'clk_fF')*1e-3*1.2**2)/64
    trace=pattern(mode)
    # Q output and final 10 fF load are included in the tree, with the
    # observed 0->1 rate. Leakage is charged for the whole routed grid.
    route=scalar(tree,'tt_pJ_bit')*trace/.25
    grid=active*cells*scalar(c,'area_mm2')/.90
    return dict(grid_sites=cells,grid_mm2=grid,grid_pct=grid/(math.pi*60**2)*100,
                raw_macro_mm2=capacity*scalar(c,'area_mm2'),tree_pJ_bit=route,
                ROM_mJ=internal,wake_mJ=wake,standby_mW=standby,tree_mJ=readbits*route,
                leakage_mW=active*scalar(tree,'tt_leak_mW_stripe'),raw_Gbit=raw,read_Gbit=readbits,
                SS_total_ns=tree['max_ss_ns'],rise_fraction=trace)

def cartridge(r,mode,topology,t,n,enabled):
    g=int(r['groups'])
    P=int(r['period'])
    x=memory(r,mode,topology)
    def gear(a,p):
        q=pick(HERE/'gear/power.csv',build='g15',mode=a,load_fF=5,corner='tt',period=p)
        assert q['all_corners_ok']=='1'
        return q
    q=gear('quiet',138)
    dyn=scalar(gear(mode,P),'incremental_pJ_raw_bit')
    # The extra prefix is 0..15 nibbles per lane. Bill the whole physical
    # 64-bit reads, including unused suffix, at the same incremental rate.
    assert np.all(enabled<=t) and np.all(enabled>=0)
    parts=dict(ROM=n*x['ROM_mJ'],wake=n*x['wake_mJ'],standby=t*x['standby_mW']*.001,
               route=n*x['tree_mJ'],tree_idle=t*x['leakage_mW']*.001,
               gear=n*x['read_Gbit']*dyn,gear_idle=32*g*.001*(
                   enabled*scalar(q)+(t-enabled)*scalar(q,'leakage_mW')))
    return parts,x

def receiver(mode,rx,P):
    def read(a,p,k='total_mW'):
        return scalar(pick(ROOT/'predictive/reader/power.csv',build=rx,mode=a,
                      period=p,load_fF=30,corner='TT'),k)
    q=read('quiet',138)
    # Event fee per group-trio in mJ.
    delta=np.interp(P,[138,196],[(read(mode,z)-read('quiet',z))*z*6e-9 for z in (138,196)])
    return q,read('quiet',138,'leakage_mW'),delta

def fast(r,mode='random',topology='reserve10',source='assumption85',policy='on',kv=16,rx='both',phase=.6,detail=False):
    m,g,P=ref(r).values()
    assert policy in ('on','burst','park')
    clocks='private' if policy=='park' else 'on'
    t,old,n,c=integrate(r,mode,'encoded',source,clocks=clocks,kv=kv,rx=rx,phase=phase,details=True)
    x=pick(ROOT/'acceptance/rates.csv',case=source)
    _,a,d,*_=replay(m,g,(float(x['p_first']),float(x['p_second_given_first'])),kv,'serial',1)
    gaps=a+d
    enabled=t-gaps
    if policy!='on':enabled=n*(int(r['trios'])*P*6e-6+30e-6)
    parts,fees=cartridge(r,mode,topology,t,n,enabled)
    # Drop the original memory, the digital pair, and the entire switched
    # analog term. Keep all other components, including idle, strobe and phase.
    for k,v in c.items():
        if k not in ('storage_idle','wake','read','endpoint','switching'):parts[k]=v
    z=pick(HERE/'link/channel.csv',corner='tt',pattern=mode)
    quiet=pick(ROOT/'translation/array.csv',corner='tt',pattern='idle')
    per=(scalar(z,'total_fJ')-scalar(quiet,'total_fJ'))*.001
    assert int(z['wide_ok'])
    parts['wire']=n*fees['raw_Gbit']*per
    idle,sleep,inc=receiver(mode,rx,P)
    parts['receiver']=g*((t-gaps)*idle*.001+sleep*gaps*.001+n*int(r['trios'])*inc)
    if detail:return t,n,parts
    def avg(v):return v.sum()/t.sum()/ETA
    all_in=sum(parts.values())/ETA
    total=all_in.sum()/t.sum()
    out=dict(**ref(r),mode=mode,topology=topology,source=source,policy=policy,KV=kv,rx=rx,phase=phase,
        wires=g*32,grid_sites=fees['grid_sites'],grid_pct=fees['grid_pct'],SS_total_ns=fees['SS_total_ns'],
        tree_pJ_bit=fees['tree_pJ_bit'],tps=512000/t.mean(),p05=np.quantile(512000/t,.05),
        prior_no_route_W=old.sum()/t.sum(),input_W=total,mJ_token=all_in.mean()/512,
        under1=int((all_in<t).sum()),timely100=int((t<=5120).sum()),timely150=int((t<=512000/150).sum()),
        joint100=int(((t<=5120)&(all_in<t)).sum()),joint150=int(((t<=512000/150)&(all_in<t)).sum()))
    for k,v in parts.items():out[k+'_mW']=avg(v)*1000
    return out

def slow(r,mode='random',topology='reserve10',overlap=False,policy='on',phase=2.):
    # This case retains the 55 nm receiver, the old direct analog pattern,
    # and existing common reserves. No predictive or downshifted RX.
    m,g,p=ref(r).values()
    ms,t,bg,fee=direct(m,g,p,mode,overlap=overlap,phase=phase,attention_util=.70,trace=True)
    old=sum(fee.values())+sum(bg.values())*t
    original=(bg['ROM']+bg['tx'])*t+fee['ROM']+fee['wake']+fee['tx']
    if policy=='burst':enabled=t*0+int(r['trios'])*p*6e-6+30e-6
    else:
        assert policy=='on'
        enabled=t
    parts,x=cartridge(r,mode,topology,t,np.ones_like(t),enabled)
    def W(y):return y.sum()/t.sum()/ETA
    residue=old-original
    new=residue+sum(parts.values())
    return dict(**ref(r),mode=mode,topology=topology,overlap=int(overlap),policy=policy,phase=phase,
        grid_sites=x['grid_sites'],grid_pct=x['grid_pct'],tree_pJ_bit=x['tree_pJ_bit'],
        old_W=W(old),other_W=W(residue),input_W=W(new),mJ_token=new.mean()/ETA,
        worst_ms=ms.max(),hits=int((ms<=100).sum()),paced_tps=1000/t.mean(),
        all_10_under1=int(ms.max()<=100 and W(new)<1),
        **{k+'_mW':W(v)*1000 for k,v in parts.items()})

def many():
    for r in rows(HERE/'offset_plans.csv')[:18]:
        for path in ('reserve10','choice10','choice_detour'):
            for mode in ('quantized','random'):
                yield fast(scenario(*ref(r).values()),mode,path)

def stress():
    for row in rows(HERE/'offset_plans.csv')[:18]:
        r=scenario(*ref(row).values())
        for opts in ({},dict(policy='burst'),dict(policy='park',kv=9,rx='base'),dict(phase=2.)):
            yield fast(r,**opts)
        if int(r['model_B'])==8:
            for rate in ('eagle_sharegpt','dflash_sharegpt'):
                yield fast(r,source=rate)

def single():
    for r in rows(HERE/'offset_plans.csv')[18:]:
        for path in ('reserve10','choice_detour'):
            for mode in ('random','quantized'):
                for ov in (True,False):
                    for policy in ('on','burst'):
                        for phase in (2.,.6):
                            yield slow(r,mode,path,ov,policy,phase)

if __name__=='__main__':
    save(HERE/'single.csv',list(single()))
    save(HERE/'fast.csv',list(many()))
    save(HERE/'stress.csv',list(stress()))
