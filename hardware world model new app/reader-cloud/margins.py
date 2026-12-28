"""Paired movement and idle sensitivities on unpadded response times."""
from itertools import product
from functools import lru_cache
import numpy as np
from challenge import stress
from system import pick, rows, save

ETA=.90
N=4096
MAC_IDLE=.6  # additional assumed fee per group for two extra issue banks
REFERENCE_ROM=float(pick('../reader-prototype/rom/corners.csv',corner='TT1P2V85CCTYP')['dynamic_pJ_read'])/64

@lru_cache(None)
def profile(traffic):
    # Clocked zero baselines are separated from per-wire data increments.
    zero=float(pick('analog/idle.csv',name='tt_idle')['total_fJ'])*.001
    name={'random':'tt_ports_long','quantized':'tt_ports_quant_long'}[traffic]
    full=float(pick('analog/handoff.csv',name=name)['total_fJ'])*.001
    idle=sum(float(x['total_mW']) for x in rows('idle-eco/idle.csv'))
    fast=sum(float(pick(path,corner='tt',traffic=traffic,target=0)['total_mW'])
             for path in ['digital/results.csv','digital/check/results.csv'])
    strobe=float(pick('../reader-recheck/clock/results.csv',rate=1,c_pf=.8,vio=.3,
                lanes=32,width=32,tail=2,corner='tt',step=3)['total_mW'])
    check=float(pick('analog/idle.csv',name='tt_idle')['refbias_fJ'])*.064
    assert abs(check-.45)<.0001
    return dict(analog_idle_mW=zero*64,digital_idle_mW=idle,strobe_mW=strobe,
                data_pJ=full-zero,frame_pJ=(fast-idle)/64,analog_active_mW=full*64,
                digital_active_mW=fast)

def scenarios():
    yield 'target',.070,.080,1.
    yield 'macro_event',REFERENCE_ROM,.080,1.
    yield 'macro_plus_20fJ',REFERENCE_ROM+.020,.080,1.
    yield 'macro_plus_50fJ',REFERENCE_ROM+.050,.080,1.
    yield 'distribution_300fJ',.300,.080,1.
    yield 'clock_x2',.070,.080,2.
    yield 'macro_clock_x2',REFERENCE_ROM,.080,2.
    a=profile('random')
    analog_floor=a['analog_idle_mW']+a['strobe_mW']+1.2
    # Keep link incremental energy at target, change only the idle baseline.
    yield 'analog_idle_inclusive_floor',.070,.080,analog_floor-MAC_IDLE
    yield 'analog_idle_plus_replicas',.070,.080,analog_floor
    for traffic in ['random','quantized']:
        a=profile(traffic)
        variable=a['data_pJ']+a['frame_pJ']
        fixed=a['analog_idle_mW']+a['digital_idle_mW']+a['strobe_mW']
        yield 'increment_'+traffic,.070,variable,1.
        for dll in [.6,2.]:
            yield f'front_{traffic}_{dll}',REFERENCE_ROM,variable,fixed+2*dll

def ceiling99(allowed):
    # For strict power < 1 W this threshold is an exclusive upper endpoint.
    return float(np.sort(allowed)[len(allowed)-int(np.ceil(.99*N))])

def evaluate(model,g,p,rate=100):
    t,energy,passes=stress(model=model,g=g,p=p,burst=True,limit=rate,
                           folds=4,util=.70,return_trials=True)
    store=model*4.25*137/136
    line=model*4.25*138/136
    # mJ / ms = W. The unmodified 0.6 mW parallel issue fee stays in residual.
    residual=energy*ETA-passes*(store*.07+line*.08)-t*g*.001
    ok=t<=512000/rate
    slack=(t-energy)*ETA
    headroom=slack.sum()
    allowance=.07+slack/(passes*store)
    threshold=ceiling99(np.where(ok,allowance,-np.inf))
    caps=dict(mean_max_rom_pJ=.07+headroom/(passes.sum()*store),
              mean_max_clock_mW=1+headroom*1000/(g*t.sum()),
              mean_max_total_group_mW=1+MAC_IDLE+headroom*1000/(g*t.sum()),
              mean_max_link_pJ=.08+headroom/(passes.sum()*line),
              joint99_max_rom_pJ=threshold if np.isfinite(threshold) and threshold>=0 else '',
              body_Gbps=model*4.25*passes.sum()*1000/t.sum(),
              busy_slots=passes.sum()*line*1000/(t.sum()*g*64))
    for tag,rom,wire,idle in scenarios():
        # Only replace the three terms we swept. Replica clocks remain in residual.
        mJ=(residual+passes*(store*rom+line*wire)+idle*g*t/1000)/ETA
        # A divider may share TX voltage. Its 0.45 mW is already in analog idle.
        # In hybrid rows only, quote an alternate efficiency on this term alone.
        ref_mW=.45 if tag.startswith(('front_', 'analog_idle_')) else 0.
        delta_ref_W=ref_mW*g*.001*(1/.60-1/ETA)
        power=mJ/t
        yield dict(model_B=model,groups=g,p=p,target_tps=rate,scenario=tag,
                   ROM_pJ_stored_bit=rom,link_pJ_raw_bit=wire,group_idle_mW=idle,
                   extra_replica_mW=MAC_IDLE,aggregate_tps=512000*N/t.sum(),
                   input_W=mJ.sum()/t.sum(),divider_mW_group=ref_mW,
                   input_if_divider_at_60pct_W=mJ.sum()/t.sum()+delta_ref_W,p99_reply_W=np.quantile(power,.99),
                   rate_pass=int(ok.sum()),joint_pass=int((ok&(power<1)).sum()),trials=N,**caps)

def sweep():
    for model in [8,14]:
        for g,p,rate in product([40,43,44,45,46,47,48,49,50,51,52,56,64] if model==8 else [64,96],
                                [.70,.85,.95],[100,125,150]):
            yield from evaluate(model,g,p,rate)

if __name__=='__main__':
    save('margins.csv',list(sweep()))
