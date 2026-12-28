"""Sum the 55 nm storage array, translated link and predictive player in rail mJ."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
D=Path(__file__).resolve().parent
ROOT=D.parent
sys.path.insert(0,str(ROOT/'cadence'))
from cost import evaluate,replay,profile,sleep,pick,scalar,rows,save,price,ETA,hop,RAM,TT,readout
ROM=ROOT/'storage-service'
PHY=ROOT/'translation'

def scenario(m,g,P):
    return pick(ROOT/'cadence/passes.csv',model_B=m,groups=g,period=P,layout='ordered',guard=32)

def ref(r):
    return {k:int(r[k]) for k in ('model_B','groups','period')}

@lru_cache(None)
def digital(mode,P,rx):
    """Digital idle, leakage (mW/group), activity increment (mJ/group/trio)."""
    def power(p,tag,key='total_mW'):
        return sum(scalar(pick(ROOT/'predictive/reader/power.csv',build=b,corner='TT',
                          load_fF=f,mode=tag,period=p),key) for b,f in [('tx',5),(rx,30)])
    q=float(np.interp(P,[138,196],[power(p,'quiet') for p in (138,196)]))
    fee=np.interp(P,(138,196),[(power(p,mode)-power(p,'quiet'))*p*6e-9 for p in (138,196)])
    return q,power(138,'quiet','leakage_mW'),float(fee)

@lru_cache(None)
def analog(mode,pattern):
    active=pick(PHY/(pattern+'.csv'),pattern=mode,corner='tt',lanes=32,load_fF=10)
    idle=pick(PHY/'array.csv',pattern='idle',corner='tt',lanes=32,load_fF=10)
    # Additional 0.30 V conversion sensitivity covers I/O and the divider.
    # Other rails still use 90%, as does the separately simulated strobe.
    def tag(r):return scalar(r,'refbias_fJ')+scalar(r,'tx_io_fJ')
    def total(r):return scalar(r,'total_fJ')
    return (total(idle)*.064,(total(active)-total(idle))*.001,tag(idle)*.064,
            (tag(active)-tag(idle))*.001,int(active['wide_ok']))

def integrate(r,mode='random',pattern='array',source='assumption85',packing='dense',
              kv=16,clocks='on',phase=.60,rx='both',sync='serial',copies=1,eta_vio=.90,
              details=False):
    key=ref(r)
    m,g,P=key.values()
    rate=pick(ROOT/'acceptance/rates.csv',case=source)
    p=float(rate['p_first']),float(rate['p_second_given_first'])
    t,old,n,oldparts=evaluate(r,mode=mode,p=p,clocks=clocks,kv=kv,sync=sync,
        copies=copies,phase=phase,rx=rx,return_trials=True)
    _,a,d,*_=replay(m,g,p,kv,sync,copies)
    gaps=a+d
    on=t-gaps
    # Preserve computation, movement on the player, KV, attention and draft.
    # Remove ALL previous stationary memory, reference, digital endpoints and clocks.
    parts={k:v for k,v in oldparts.items() if k not in ('common','ROM','data','interface')}
    parts['common']=t*.10
    mem=pick(ROM/'energy.csv',**key,packing=packing,parallel=896)
    shape=pick(ROM/'capacity.csv',**key,packing=packing)
    raw=scalar(shape,'wire_B')*8e-9
    read=scalar(shape,'read_B')*8e-9
    trios=int(r['trios'])
    assert raw==g*trios*3*138*128e-9 and int(shape['weight_slots'])==int(r['padded_weights'])
    assert np.all(n*trios*P*6e-6<=on+1e-8)
    count=int(shape['macros'])
    h=pick('overlap/width.csv',temp_C=85,parallel=896,stack=2,virtual_pF=10)
    periods=int(shape['sets_per_group'])
    active=6*g
    assert periods*active==count
    # One extra set simultaneously warm for the serial lead interval per set.
    floor=(active*scalar(h,'enabled_uW')+(count-active)*scalar(h,'sleep_uW'))*1e-6
    extra=active*(scalar(h,'awake_standby_uW')-scalar(h,'sleep_uW'))*1e-6
    parts['storage_idle']=t*floor
    parts['wake']=n*(scalar(mem,'wake_mJ_pass')+periods*(active+16)*1e-6*extra)
    parts['read']=n*(scalar(mem,'tt_read_mJ_pass')+scalar(mem,'clk_pin_mJ_pass'))
    # Always-on excursions use one 32-wire group at 64 Gbit/s. The simulated
    # all-zero window contains the reference divider as well as local clocks.
    idle,data,vio,wire,screen=analog(mode,pattern)
    q,leak,delta=digital(mode,P,rx)
    strobe=profile(mode)['strobe_mW']
    parked,_,saved=sleep()
    assert 2*phase>=saved
    parts['switching']=n*raw*data
    parts['analog_floor']=(on*idle+gaps*.45)*g*.001
    parts['forward_phase']=((on*strobe+gaps*parked)+2*phase*t-saved*gaps)*g*.001
    parts['endpoint']=g*((q*on+leak*gaps)*.001+n*trios*delta)
    vlow=n*raw*wire+(on*vio+gaps*.45)*g*.001
    assert np.all(vlow<=parts['switching']+parts['analog_floor'])
    # All values are at the rails until this line.
    energy=sum(parts.values())/ETA+vlow*(1/eta_vio-1/ETA)
    def meanW(e):return e.sum()/t.sum()
    if details:return t,energy,n,parts
    watts=meanW(energy)
    out=dict(**key,mode=mode,stimulus=pattern,tt_screen=screen,source=source,packing=packing,
             kv_bits=kv,clocks=clocks,phase_mW_end=phase,rx=rx,draft=sync,cache_reads=copies,
             eta_vio=eta_vio,wires=g*32,raw_fraction=138/P,terminal_ports=r['sink_ports'],
             area_mm2=shape['area_mm2'],passes_s=n.sum()*1000/t.sum(),tokens_pass=512/n.mean(),
             read_Tbps=meanW(n*read),raw_Tbps=meanW(n*raw),tps=512000/t.mean(),
             p05=np.quantile(512000/t,.05),prev_W=meanW(old)/ETA,input_W=watts,
             mJ_token=energy.mean()/512,margin_mW=1000*(1-watts),
             max_extra_pJ_read_bit=(1-watts)*ETA/meanW(n*read),
             converter_delta_mW=meanW(vlow)*(1/eta_vio-1/ETA)*1000)
    for k,v in parts.items():out[k+'_mW']=1000*meanW(v)/ETA
    for threshold in (100,150):
        hit=t<=512000/threshold
        out['timely'+str(threshold)]=int(hit.sum())
        out['joint'+str(threshold)]=int((hit&(energy<t)).sum())
    return out

def cases():
    for v in rows(ROM/'startup.csv'):yield scenario(*ref(v).values())

def entries(stimuli=('array','encoded')):
    for r in cases():
        for mode in ('quantized','random'):
            for stimulus in stimuli:
                yield integrate(r,mode,stimulus)

def sensitivity():
    for r in cases():
        for opt in ({},dict(kv=9),dict(clocks='private'),dict(phase=2.),dict(eta_vio=.60),
                    dict(rx='base'),dict(packing='aligned'),dict(copies=3),dict(sync='fused'),
                    dict(kv=9,clocks='private',rx='base'),dict(kv=9,clocks='private',rx='base',sync='fused')):
            yield integrate(r,pattern='encoded',**opt)
        if r['model_B']=='8':
            for tag in ('eagle_sharegpt','dflash_sharegpt','peagle_sanity'):
                yield integrate(r,source=tag,pattern='encoded')

if __name__=='__main__':
    save(D/'balance.csv',list(entries()))
    save(D/'sensitivity.csv',list(sensitivity()))
