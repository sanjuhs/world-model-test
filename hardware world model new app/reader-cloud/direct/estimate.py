"""Direct dense single-position decode. All delays ms, bit totals Gbit, rail costs mJ."""
import sys,math
from functools import lru_cache
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'arithmetic'))
from account import NET,RAM,TT,scalar,ETA,block,fold,hop,pick,profile,REFERENCE_ROM,save
from system import workload,forecast,rows

def pack(activity):
    return pick(HERE/'packing/power.csv',build='tree',mode=activity,corner='tt',load_fF=100)

@lru_cache(None)
def price(mode,period):
    """mW idle and incremental pJ per three frames. No time stretching of clocks."""
    def event(block,a,p):
        key=dict(mode=a,corner='tt',period=p)
        if block=='tx':
            return scalar(pick(NET/'phy/power.csv',build='tx73',**key))
        if block=='rx':
            return scalar(pick(NET/'phy/drive/power.csv',build='hf16-102-24',load_fF=100,**key))
        return scalar(pick(NET/'handoff/power.csv',build='loaded16',corner='tt',
                           mode=a if a=='quiet' else a+'_'+str(p),method='activity' if a=='quiet' else 'paced'))
    def interpolate(name):
        q=event(name,'quiet',138)
        x=[(event(name,mode,p)-q)*6*p for p in (138,196)]
        return q,float(np.interp(period,[138,196],x))
    return [interpolate(k) for k in ('tx','rx','bridge')]

@lru_cache(None)
def controller(banks):
    def rec(tag):return pick(HERE/'activation/driven_power.csv',banks=banks,corner='tt',mode=tag)
    read=max(scalar(rec(k),'increment_pJ') for k in ('cycle','repeat','burst'))
    write=max(scalar(rec(k),'increment_pJ') for k in ('sparse','write'))
    rise=max(scalar(rec(k),'rising_Q')/int(rec(k)['operations']) for k in ('cycle','repeat','burst'))
    return scalar(rec('quiet')),read,write,rise

@lru_cache(None)
def attention_price(m,mode):
    return forecast(m,10,mode)['attention_pJ']

@lru_cache(None)
def route_plan(m,g,p):
    """Repeat the independent physical checks when extending the archived grid."""
    existing=[x for x in rows(HERE/'route/passes.csv') if int(x['model_B'])==m and
              int(x['groups'])==g and int(x['period'])==p and x['positions']=='1']
    if existing:
        row,=existing
        return row
    from route.route import shapes,projection,summarize
    from route.validate import verify
    assert m==8 and 8<=g<=12 and 138<=p<=196
    projections=[projection(m,g,p,1,*shape) for shape in shapes(m)]
    for r in projections:
        assert verify(r)==r['live_chunks']
    row,=summarize(projections)
    assert row['guard_ok'] and row['dwell_ok'] and row['single_sink_tail_cycles']==row['tail_cycles']
    return row

@lru_cache(None)
def service(m,g,p,overlap,start,kv_bits,attention_util=None):
    """Shared capacity, four W4 issue slots per attention MAC."""
    q=route_plan(m,g,p)
    L={8:32,14:48}[m]
    kv,att,dispatch=workload(m,start+np.arange(512),kv_precision=kv_bits)
    x=kv*1000/min(256,4*g)
    # None explicitly reproduces the initial issue-throttled reference.
    # A fixed utilization separates local attention from cartridge stalls.
    u=137/p if attention_util is None else attention_util
    assert 0<u<=1
    y=att*1000/min(2000,g*3*4096*u/(137*6*4))
    rest=np.maximum(x,y) if overlap else x+y
    # Add two cycles for SRAM prime per projection. Keep the conservative
    # 72-slot tail even with a new 24-slot packer. Charge 50 us miscellaneous.
    base=scalar(q,'pass_ms')+dispatch+(4*L+1)*12e-6+.05
    return q,kv*8,att,x,y,rest+base

def player(m,g,p,mode='random',rom=.30,overlap=True,start=2048,kv_bits=16,phase=2.,q_fF=112,
           kv_fee=4.,trace=False,attention_util=None):
    q,kv,att,x,y,ms=service(m,g,p,overlap,start,kv_bits,attention_util)
    trios=int(q['trios'])
    n=g*trios
    w=int(q['padded_weights'])*1e-9
    raw=n*3*138*128e-9
    stored=n*3*2193*8e-9
    assert abs(w*1e9-n*24*512)<.01 and p>=138
    active=trios*138*6e-6
    assert np.all(active<ms)
    # Every 100 ms deadline starts at the later of arrival or prior completion.
    # No credit for a backlog that catches up on a later token.
    paced=np.maximum(100,ms)
    a=profile(mode)
    static=dict(common=.08,misc=.03,reserve=.05,phase=g*.002*phase,
                analog=g*.001*a['analog_idle_mW'],clock=g*.001*a['strobe_mW'])
    event=dict(analog=raw*a['data_pJ'])
    for key,(quiet,increment) in zip(('tx','rx','bridge'),price(mode,p),strict=True):
        static[key]=g*.001*quiet
        event[key]=n*increment*1e-9
    h=pick('overlap/width.csv',temp_C=85,parallel=896,stack=2,virtual_pF=10)
    # One 64-bit by 2048 bank has 16 KiB. Round at the group boundary.
    banks=g*math.ceil(3*trios*2193/16384)
    awake=6*g
    static['ROM']=1e-6*(awake*(scalar(h,'enabled_uW')+scalar(h,'standby_uW'))+
                        (banks-2*awake)*scalar(h,'sleep_uW'))
    event.update(ROM=stored*rom,wake=banks*scalar(h,'total_wake_pJ')*1e-9,
                 KV=kv*kv_fee,attention=att*attention_price(m,mode))
    static.update(engine=g*.003*scalar(block('wide','quiet')),fold=g*.003*scalar(fold('quiet')),
                  packer=g*.001*scalar(pack('quiet')),ring=g*.001*scalar(hop('quiet',200)))
    event.update(engine=w*scalar(block('wide',mode),'increment_pJ_MAC'),
                 fold=w*scalar(fold(mode),'incremental_pJ_MAC'),
                 packer=n*scalar(pack('random'),'increment_pJ'),
                 ring=int(q['source_scalars'])*scalar(hop('inject',200),'increment_pJ')+
                      int(q['merged_scalars'])*scalar(hop('merge',200),'increment_pJ'))
    event['packer']*=1e-9
    event['ring']*=1e-9
    mem=pick(RAM/'views.csv',macro='256x128',corner=TT)
    cap=pick(RAM/'controller/limits/limits.csv',corner=TT,clk_slew_ps=100,input_slew_ps=100,q_load_fF=20)
    ram_W=(scalar(mem,'enabled_uW')+scalar(cap,'clk_fF')*1.2**2/6)*1e-6
    rd=scalar(mem,'read_pJ')
    wr=scalar(mem,'write_pJ')
    idle,read,write,rises=controller(int(q['activation_banks_per_group']))
    static['activation']=g*.001*idle+ram_W*int(q['activation_macros'])
    static['buffers']=ram_W*int(q['buffer_macros'])
    Q=q_fF*.001*1.2**2
    event['activation']=1e-9*(int(q['reads'])*(rd+read+rises*Q)+int(q['fill_writes'])*(wr+write+32*Q))
    event['buffers']=1e-9*int(q['buffer_reads'])*(rd+wr+2*32*Q)
    # Same 0.5 pJ/bit source and 0.1 per receiving group as the verifier.
    event['broadcast']=int(q['fill_cycles'])*128e-9*(.5+.1*g)
    floor=sum(static.values())
    energy=sum(event.values())
    if trace:return ms,paced,static,event
    mean=energy.mean()
    avg=mean/paced.mean()+floor
    out=dict(model_B=m,groups=g,wires=g*32,period=p,mode=mode,ROM_pJ=rom,overlap=int(overlap),
             context=start,KV_bits=kv_bits,KV_pJ=kv_fee,phase_mW_end=phase,Q_fF=q_fF,
             wire_duty=138/p,compute_duty=137/p,guard72=int(q['guard_ok']),
             guard24=int(int(q['max_dwell'])<=min(114,p-34)),nominal85=int(138/p<=.85),
             banks=banks,physical_ROM_mm2=banks*scalar(pick('../reader-prototype/rom/corners.csv',
                 corner='TT1P2V85CCTYP'),'area_mm2'),stored_Gbit=stored,raw_Gbit=raw,
             dense_ms=scalar(q,'pass_ms'),KV_ms=x.mean(),attention_ms=y.mean(),
             worst_ms=ms.max(),mean_ms=ms.mean(),fast_tps=1000/ms.mean(),
             deadline_hits=int((ms<=100).sum()),paced_tps=1000/paced.mean(),
             clocked_input_W=floor/ETA,fast_input_W=(floor+mean/ms.mean())/ETA,
             input_W=avg/ETA,mJ_token=(mean+floor*paced.mean())/ETA,
             max_ROM_pJ=rom+(ETA-avg)*paced.mean()/stored,
             all_10_under1=int(ms.max()<=100 and avg<ETA))
    for k in sorted(set(event)|set(static)):
        out[k+'_mW']=(static.get(k,0)+np.mean(event.get(k,0))/paced.mean())*1000/ETA
    return out

def sweep():
    for row in rows(HERE/'route/passes.csv'):
        if row['positions']!='1':continue
        m,g,p=[int(row[k]) for k in ('model_B','groups','period')]
        for mode in ('quantized','random'):
            for rom in (.30,REFERENCE_ROM,.60):
                for overlap in (True,False):
                    yield player(m,g,p,mode,rom,overlap)

def stress():
    for m,g,p in [(8,8,138),(8,8,160),(8,10,160),(8,12,196),(8,16,196),
                  (14,14,138),(14,16,160),(14,20,196)]:
        for opt in ({},dict(phase=.6),dict(phase=6.),dict(q_fF=56),dict(q_fF=150),dict(start=512),
                    dict(start=4096),dict(start=8192),dict(kv_bits=9),dict(kv_fee=.5),
                    dict(kv_bits=9,kv_fee=.5,phase=.6,rom=REFERENCE_ROM)):
            yield player(m,g,p,**opt)

if __name__=='__main__':
    save(HERE/'systems.csv',list(sweep()))
    save(HERE/'stress.csv',list(stress()))
