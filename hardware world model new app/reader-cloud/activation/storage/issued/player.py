"""Replace only explicit costs and retain all previous reply-level variability."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'controller'))
from budget import evaluate,ETA,TT,HOT
from system import save,pick,forecast

MAC='stream/clocked/power.csv'
BRIDGE='bridge-eco/bridge.csv'
CASES=((8,48),(8,56),(8,64),(8,72),(8,84),(14,96))

def engine(activity):
    return pick(MAC,method='vcd_clock',variant='tap16',corner='tt',activity=activity)

def finite(m,g,compact=True,front='goal',logic='goal',price=.2,cap=56,corner=TT,return_trials=False):
    b,dur,rail,n=evaluate(m,g,front=front,before_local=True)
    work=pick(HERE.parent/'ownership/budget.csv',model_B=m,groups=g,corner=corner,
              mode='ring' if compact else 'broadcast')
    build='early' if compact else 'p8'
    def get(tag):
        return pick(HERE/'power.csv',build=build,corner='tt',pattern=tag)
    # Use the larger incremental digital estimate and the larger Q count
    # independently. Either is a sensitivity to short, repeated random traces.
    active=[get(tag+str(m)) for tag in ('repeat','rotate')]
    fee=max(float(r['incremental_pJ_bit']) for r in active)
    rising=max(int(r['rising_Q']) for r in active)/49152
    q=rising*cap*1e-3*1.2**2
    ram=float(work['read_mJ'])+float(work['write_mJ'])
    ram_idle=float(work['leak_and_CLK_mW'])*.001
    ctl_idle=g*float(get('quiet')['total_mW'])*.001
    assert abs(b['grouped_Gbit']-int(work['reads'])*128e-9)<1e-10
    net=int(work['ring_byte_hops'])*8e-9*price
    static=dur*(ctl_idle+ram_idle)
    controller=n*b['grouped_Gbit']*(fee+q)
    # The new engine and bridge replace the dense W4 arithmetic fee and
    # the replica overhead. Attention, drafting and KV remain at prior targets.
    mac=bridge=0.
    if logic!='goal':
        assert front in ('quantized','random') and logic=='tap16'
        e=engine(front)
        quiet=float(engine('quiet')['total_mW'])
        busy=float(e['increment_pJ_MAC'])
        qbridge,abridge=[float(pick(BRIDGE,variant='retimed',corner='tt',activity=a)['total_mW'])
                         for a in ('quiet',front)]
        # One bridge feeds three engines. Their three verification replicas
        # see identical weights. Fanout buffers to replicas remain unpriced.
        mac=n*b['padded_B']*3*(busy-.20)+dur*g*(9*quiet-.6)*.001
        bridge=dur*g*qbridge*.001+n*b['padded_B']*(abridge-qbridge)/(3*float(e['offered_GMAC_s']))
    totals=rail+static+controller+n*(ram+net)+mac+bridge
    if return_trials:
        return b,dur,totals,n
    energy=totals/ETA
    tps=512000/dur.mean()
    power=energy.sum()/dur.sum()
    def mw(cost):
        return np.sum(cost)*1000/dur.sum()/ETA
    return dict(model_B=m,groups=g,build=build,front=front,compute=logic,SRAM=corner,
                Q_fF=cap,hop_pJ=price,prior_mW=mw(rail),RAM_mW=mw(dur*ram_idle+n*ram),
                control_mW=mw(dur*ctl_idle+controller),hop_mW=mw(n*net),replacement_mW=mw(mac+bridge),
                aggregate_tps=tps,p05_tps=np.quantile(512000/dur,.05),input_W=power,mJ_token=energy.mean()/512,
                both100=int(((dur<=5120)&(energy<dur)).sum()),both150=int(((dur<=512000/150)&(energy<dur)).sum()),
                rail_room_mJ_pass=(ETA*dur.sum()-totals.sum())/n.sum(),
                power_headroom_mW=(1-power)*1000,peak_pending_B=int(work['peak_pending_partial_B']))

def sweep():
    for m,g in CASES:
        for compact in (False,True):
            # The earlier two-sided geometry is a proxy for the full layout.
            # Single-bank Q loads are swept independently.
            base=56 if compact else 112
            for cap in ([20,56,80,150] if compact else [20,112,164]):
                for cost in (0,.2,.5):
                    yield finite(m,g,compact,price=cost,cap=cap)
            yield finite(m,g,compact,cap=base,corner=HOT)
            for mode in ('quantized','random'):
                for logic in ('goal','tap16'):
                    yield finite(m,g,compact,mode,logic,cap=base)

def direct():
    # Same direct decode as retimed.csv. Isolate the engine substitution
    # without repricing attention from a W4 trace or adding speculation.
    for m in (8,14):
        for rate in (10,100,150):
            for mode in ('quantized','random'):
                for fit in ((False,True) if rate==10 else (True,)):
                    r=forecast(m,rate,mode,fit=fit,folds=4)
                    g=r['groups']
                    busy=float(engine(mode)['total_mW'])
                    idle=float(engine('quiet')['total_mW'])
                    new=3*g*.001*(idle+(busy-idle)*r['mac_duty'])
                    revised=r['input_W']+(new-r['scaled_MAC_W'])/ETA
                    yield dict(model_B=m,tps=rate,groups=g,layout=r['layout'],activity=mode,
                               prior_W=r['input_W'],old_engine_W=r['scaled_MAC_W'],
                               engine_W=new,new_input_W=revised,mJ_token=1000*revised/rate,
                               rate_ok=r['rate_ok'],interconnect_repriced=0)

if __name__=='__main__':
    save(HERE/'player.csv',list(sweep()))
    save(HERE/'direct.csv',list(direct()))
