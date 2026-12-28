"""Substitute fixed reader, bridge and optional restricted scale hardware."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from system_cost import (scenario, anchor, engine, fold, packer, BRIDGE, CASES,
                         ETA, pick, save, profile, schedule)
from budget import basecase
from gate import sleep
from margins import REFERENCE_ROM
from park import clockable
from system import rows

def tx(mode):
    return pick(HERE.parent/'phy/power.csv',build='tx73',corner='tt',mode=mode,
                period=138 if mode=='quiet' else 196)

def rx(mode,load):
    return pick(HERE.parent/'phy/drive/power.csv',build='hf16-102-24',corner='tt',
                load_fF=load,mode=mode,period=138 if mode=='quiet' else 196)

def narrow(mode):
    return pick(HERE.parent/'narrow/handoff_power.csv',variant='driven',
                corner='tt',load_fF=100,method='vcd_clock',activity=mode)

def gate(mode):
    return pick(HERE/'power.csv',build='loaded16',corner='tt',
                method='activity' if mode=='quiet' else 'paced',
                mode='quiet' if mode=='quiet' else mode+'_196')

def new(m,g,front,logic,load=100,local='full',clocks='on',return_trials=False):
    layout='original' if g==72 else 'ordered'
    t,before,n,bg=scenario(m,g,layout,front,logic,trials=True)
    geom,_,_,_,work,_=anchor(m,g,front,logic)
    size=geom['padded_B']
    s=schedule(m,g)
    _,prior,_,_=basecase(m,g)
    stop=prior-n*(s['weight_ms']*size/m+s['dispatch_ms'])
    fill=n*int(work['fill_cycles'])*6e-6
    busy=n*geom['trios']*196*6e-6
    assert (busy+stop+fill<=t).all()
    assert local in ('narrow','full') and clocks in ('on','shared','private')
    assert logic=='tap16' or (local=='full' and clocks=='on')
    # One additional mask byte per striped frame, capacity and read.
    metadata=size*8/4096
    # A narrow 5-bit exponent offset per row would not suffice for the
    # local interface unless distributed. Charge redundant copies per
    # 512-column partial; carrying or decoding them is a separate issue.
    added_bits=metadata+(size*5/512 if local=='narrow' else 0.)
    rom=REFERENCE_ROM if front!='goal' else .07
    capacity=added_bits/8*5/1024
    meta=n*added_bits*rom+t*capacity
    digital=bridge=shifter=parked=0*t
    if front!='goal':
        # Remove every previous digital front-end component including
        # its leakage in sleep. Keep strobe, TX/RX analog and phase costs.
        a=profile(front)
        old_idle=a['digital_idle_mW']
        old_sleep=sleep()[1]
        old_raw=size*4.25*138/136
        old=n*old_raw*a['frame_pJ']+(old_idle*(t-stop)+old_sleep*stop)*g*.001
        quiet=(tx('quiet'),rx('quiet',load))
        paced=(tx(front),rx(front,load))
        def pair(records,k):return sum(float(r[k]) for r in records)
        idle=pair(quiet,'total_mW')
        running=pair(paced,'total_mW')
        leakage=pair(quiet,'leakage_mW')
        digital=g*.001*(idle*(t-stop-busy)+leakage*stop+running*busy)-old
    if logic=='tap16':
        def baseline(mode):return float(pick(BRIDGE,variant='retimed',corner='tt',activity=mode)['total_mW'])
        q=baseline('quiet')
        prior_dyn=n*size*(baseline(front)-q)/(3*float(engine(front)['offered_GMAC_s']))
        base=float(gate('quiet')['total_mW'])
        bridge=g*.001*((base-q)*t+(float(gate(front)['total_mW'])-base)*busy)-prior_dyn
        fold_unit=fold
        if local=='narrow':
            fold_unit=narrow
            delta=float(narrow(front)['incremental_pJ_MAC'])-float(fold(front)['incremental_pJ_MAC'])
            idle=float(narrow('quiet')['total_mW'])-float(fold('quiet')['total_mW'])
            shifter=n*3*size*delta+t*9*g*.001*idle
        if clocks!='on':
            gap=stop+fill
            mac_gap=gap if clocks=='private' else fill
            fixed=clockable(gate('quiet'))+9*clockable(fold_unit('quiet'))+clockable(packer('quiet'),'leak_mW')
            parked=-g*.001*(gap*fixed+9*mac_gap*clockable(engine('quiet')))
    rail=before+meta+digital+bridge+shifter+parked
    if return_trials:return t,rail,n
    factor=1000/ETA/t.sum()
    return dict(model_B=m,groups=g,layout=layout,front=front,compute=logic,local=local,clocks=clocks,
                rx_load_fF=load if front!='goal' else 0,trios=geom['trios'],mask_MB=metadata*125,
                prior_W=before.sum()/ETA/t.sum(),metadata_mW=meta.sum()*factor,reader_delta_mW=digital.sum()*factor,
                bridge_delta_mW=bridge.sum()*factor,fold_delta_mW=shifter.sum()*factor,parking_delta_mW=parked.sum()*factor,
                tps=512000/t.mean(),p05_tps=np.quantile(512000/t,.05),input_W=rail.sum()/ETA/t.sum(),
                mJ_token=rail.mean()/ETA/512,both100=int(((t<=5120)&(rail<t*ETA)).sum()),
                both150=int(((t<=512000/150)&(rail<t*ETA)).sum()))

def sweep():
    for m,g in CASES:
        yield new(m,g,'goal','goal')
        for mode in ('quantized','random'):
            for load in (50,100):
                yield new(m,g,mode,'goal',load)
                for local in ('full','narrow'):
                    for clocks in ('on','shared','private'):
                        yield new(m,g,mode,'tap16',load,local,clocks)

if __name__=='__main__':
    save(HERE/'updated.csv',list(sweep()))
