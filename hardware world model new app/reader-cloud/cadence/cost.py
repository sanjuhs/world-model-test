"""Price new timing schedules at the same frontiers as the 196-slot experiment."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
D=Path(__file__).resolve().parent
ASIC=D.parent/'predictive'
sys.path.insert(0,str(ASIC))
from cluster import price,inputs,scalar,save,ETA,pick
from account import workload,profile,REFERENCE_ROM,sleep,NET,RAM,TT,hop
from system import rows

@lru_cache(None)
def readout(m,source):
    def read(tag):
        if source=='old':
            return pick(RAM/'issued/power.csv',corner='tt',build='early',pattern=tag)
        row=pick(ASIC/'activation/power.csv',profile='local',method='vcd_clock',corner='TT',pattern=tag)
        assert row['all_corners_ok']=='1'
        return row
    active=[read(p+str(m)) for p in ('repeat','rotate')]
    fee=max(scalar(r,'incremental_pJ_bit') for r in active)
    rises=max(int(r['rising_Q']) for r in active)/49152
    return scalar(read('quiet')),128*(fee+rises*.056*1.2**2)

@lru_cache(None)
def terminals(mode,P,rx='both'):
    """Incremental mJ per trio per group, idle and leakage mW. No analog charge included."""
    def read(top,f,a,p):
        r=pick(ASIC/'reader/power.csv',build=top,corner='TT',load_fF=f,mode=a,period=p)
        assert r['all_corners_ok']=='1'
        return r
    def pair(a,p,k='total_mW'):
        return sum(scalar(read(top,f,a,p),k) for top,f in [('tx',2),(rx,30)])
    q=float(np.interp(P,[138,196],[pair('quiet',p) for p in (138,196)]))
    # mW x ns = pJ. Each group issues trios of three frames in P slow slots.
    inc=np.interp(P,[138,196],[(pair(mode,p)-pair('quiet',p))*p*6e-9 for p in (138,196)])
    return inc,q,pair('quiet',138,'leakage_mW')

@lru_cache(None)
def replay(m,g,p,kv,sync,copies):
    return workload(m,g,p,kv,copies,sync)

def evaluate(r,mode='random',front='predictive',control='local',sink='parallel',clocks='on',
             kv=16,p=.85,sync='serial',copies=1,phase=.6,rx='both',hop_mode='merge',return_trials=False):
    m,g,P,L=[int(r[k]) for k in ('model_B','groups','period','max_slots')]
    assert L<=2 and int(r['activation_macros'])==g
    assert clocks in ('on','private') and front in ('goal','predictive') and sink in ('parallel','one','four')
    n,att_ms,draft_ms,kv_gbits,att,draft=replay(m,g,p,kv,sync,copies)
    layers={8:32,14:48}[m]
    trios=int(r['trios'])
    chunks=g*trios
    assert chunks*12288==int(r['padded_weights'])
    macs=chunks*36864e-9
    raw=chunks*3*138*128e-9
    stored=chunks*3*2193*8e-9
    tail=int(r['tail_cycles'])
    queues=queue_ops=0
    sinks=int(r['sink_ports'])
    if sink=='one':
        tail=int(r['single_sink_tail_cycles'])
        sinks=1
    if sink=='four':
        assert g==56 and r['guard']=='32' and r['layout']=='ordered'
        q=pick(D/'sinks.csv',period=P,consumers=4)
        tail=int(q['tail_cycles'])
        # Conservative pair of bank resources for a 1R1W FIFO. Porting
        # and arbitration need a real implementation to validate this fee.
        queues=2*int(q['terminal_fifos'])
        queue_ops=int(q['fifo_reads'])
        assert queue_ops==int(q['fifo_writes'])==int(r['source_scalars'])
        sinks=4
    prime=(4*layers+1)*12e-6
    dispatch=(4*layers+1)*.002+.05
    wake=0 if front=='goal' else (layers+1)*8e-6
    burst=trios*P*6e-6
    filling=int(r['fill_cycles'])*6e-6
    issue=burst+filling+tail*6e-6+prime+dispatch+wake
    gaps=att_ms+draft_ms
    t=n*issue+gaps
    # The four attention slots and draft service are unchanged at every
    # weight cadence. No simultaneous target and draft execution.
    vector=int(r['fill_cycles'])*128e-9
    c=dict(common=t*(.10+stored/8*5/1024),draft=draft,attention=att*.8,KV=kv_gbits*.5,
           broadcast=n*(.05+vector*(.5+.1*g)))
    def fleet(mW,ms=t):return ms*g*.001*mW
    if front=='goal':
        c['ROM']=n*stored*.07
        c['data']=n*raw*.08
        c['interface']=fleet(1)
    else:
        a=profile(mode)
        low,_,saving=sleep()
        on=a['analog_idle_mW']+a['strobe_mW']+2*phase
        off=.45+low+2*phase-saving
        assert off>=0
        inc,quiet,leak=terminals(mode,P,rx)
        c['ROM']=n*stored*REFERENCE_ROM
        c['data']=n*raw*a['data_pJ']
        c['interface']=fleet(on+quiet,t-gaps)+fleet(off+leak,gaps)+chunks*n*inc
    # For the 7 nm logic adjust only the bridge activity per trio between
    # its two recorded periods. Engine, fold and packer use per-event fees.
    logic=price(mode)
    bridge=inputs('bridge',mode+'_138')
    correction=(scalar(bridge,'increment_pJ_MAC')-logic['bridge']['unit_pJ'])*(196-P)/58
    c['local_dynamic']=n*macs*(sum(x['unit_pJ'] for x in logic.values())+correction)
    stop=gaps+n*filling if clocks=='private' else t*0
    c['local_idle']=fleet(sum(x['quiet_mW'] for x in logic.values()),t-stop)+fleet(
        sum(x['leak_mW'] for x in logic.values()),stop)
    ram=pick(RAM/'views.csv',macro='256x128',corner=TT)
    cap=pick(RAM/'controller/limits/limits.csv',corner=TT,clk_slew_ps=100,input_slew_ps=100,q_load_fF=20)
    bank_W=(scalar(ram,'enabled_uW')+scalar(cap,'clk_fF')*1.2**2/6)*1e-6
    write=scalar(ram,'write_pJ')
    read=scalar(ram,'read_pJ')
    qrise=32*.056*1.2**2
    quiet,readout_pJ=readout(m,control)
    c['activation']=t*g*bank_W+fleet(quiet)+n*1e-9*(
        int(r['activation_reads'])*(read+readout_pJ)+int(r['fill_writes'])*(write+qrise))
    c['buffers']=t*(int(r['macros'])+queues)*bank_W+n*(int(r['reads'])+queue_ops)*(write+read+2*qrise)*1e-9
    c['ring']=fleet(scalar(hop('quiet',200)))+n*1e-9*(
        int(r['source_scalars'])*scalar(hop('inject',200),'increment_pJ')+
        int(r['merged_scalars'])*scalar(hop(hop_mode,200),'increment_pJ'))
    e=sum(c.values())
    if return_trials:return t,e,n,c
    def W(v):return v.sum()/t.sum()/ETA
    ans=dict(model_B=m,groups=g,period=P,guard=int(r['guard']),layout=r['layout'],mode=mode,
             front=front,control=control,sink=sink,sinks=sinks,clocks=clocks,kv=kv,p=p,draft=sync,copies=copies,
             phase_mW_end=phase if front!='goal' else '',RX=rx if front!='goal' else '',hop=hop_mode,
             raw_fraction=138/P,nominal85=int(138/P<=.85),dwell_spare=int(r['dwell_spare']),
             active_GBs=g*8*136/P,passes=n.mean(),tokens_pass=512/n.mean(),issue_ms=issue,
             att_ms=att_ms.sum()/n.sum(),draft_ms=draft_ms.sum()/n.sum(),tps=512000/t.mean(),
             p05_tps=np.quantile(512000/t,.05),input_W=W(e),mJ_token=e.mean()/512/ETA,
             margin_mW=1000*(1-W(e)),excluding_ROM_reads_and_link_W=W(e-c['ROM']-c['interface']-c['data']),
             ROM_pJ_limit=(ETA*t.sum()-e.sum()+c['ROM'].sum())/n.sum()/stored)
    for k,v in c.items():ans[k+'_mW']=1000*W(v)
    for limit in (100,150):
        hit=t<=512000/limit
        ans['hit'+str(limit)]=int(hit.sum())
        ans['joint'+str(limit)]=int((hit&(e<ETA*t)).sum())
    return ans

def sweep():
    for r in rows(D/'passes.csv'):
        for sink in (('parallel','one','four') if r['groups']=='56' and r['guard']=='32' and r['layout']=='ordered'
                     else ('parallel','one')):
            for mode in ('random','quantized'):
                for front in ('goal','predictive'):
                    yield evaluate(r,mode,front,sink=sink)

def examples():
    for m,g in [(8,48),(8,56),(8,64),(8,72),(8,84),(14,96)]:
        for P in (138,163,196):
            r=pick(D/'passes.csv',model_B=m,groups=g,period=P,layout='ordered',guard=32)
            for front in ('goal','predictive'):
                for opts in ({},dict(control='old'),dict(kv=9),dict(p=.7),dict(p=.95),dict(p=1.),
                             dict(sync='fused'),dict(clocks='private'),dict(clocks='private',kv=9),
                             dict(copies=3),dict(hop_mode='quarter'),dict(kv=9,sync='fused',clocks='private')):
                    yield evaluate(r,front=front,**opts)
                if front=='predictive':
                    for opts in (dict(phase=2.),dict(rx='base')):
                        yield evaluate(r,front=front,**opts)

if __name__=='__main__':
    save(D/'cost.csv',list(sweep()))
    save(D/'alternatives.csv',list(examples()))
