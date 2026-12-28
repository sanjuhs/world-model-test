"""Recombine aligned passes. All time in ms, energies in rail mJ before conversion."""
from pathlib import Path
import sys
from math import ceil
from functools import lru_cache
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from price import baseline
from gate import sleep,schedule
from margins import profile, REFERENCE_ROM
from system import pick,rows,save

TT='tt1p2v25cctyp'
HOT='tt1p2v85cctyp'
LEAK='ff1p32v125ccmin'
ETA=.90
scenarios=[(8,g) for g in (44,45,46,47,48,49,50,52,56,64,68,70,72,80)]+[(14,g) for g in (80,96,112,128)]
@lru_cache(None)
def basecase(model,g):
    return baseline(model,g,'serial')


def evaluate(model,g,layout='split16',corner=TT,clocks='edges',q_load=20,front='goal',before_local=False):
    b,t,energy,n=basecase(model,g)
    packed=not layout.startswith('raw')
    template=pick(HERE.parent/'service.csv',groups=48 if model==8 else 96,
                  macro='256x128',corner=corner,packed=int(packed),extra_pJ_bit=0)
    # Replay event counts come from this geometry. Only the per-projection fill
    # and prime time can be reused across group counts for the same model.
    mem=pick(HERE.parent/'views.csv',macro='256x128',corner=corner)
    cap=pick(HERE/'limits/limits.csv',corner=corner,clk_slew_ps=100,input_slew_ps=100,q_load_fF=20)
    step=128 if packed else 96
    banks=ceil(b['group_B']*8/(256*step))
    assert banks==(11 if packed else 14)
    fill=int(template['fill_cycles'])
    assert fill*step==round(b['vector_Mbit']*1e6)
    reads=b['trios']*128*96//step
    assert reads*step*g==round(b['grouped_Gbit']*1e9)
    sram=g*(reads*float(mem['read_pJ'])+fill*float(mem['write_pJ']))*1e-9
    leak=banks*g*float(mem['enabled_uW'])*1e-6
    prime=float(template['added_ms_pass'])
    dur=t+n*prime
    size=b['padded_B']
    common=.1+size*4.25*137/136/8*5/1024+g*.0016
    # baseline() contains neither the selector nor any local SRAM fees.
    rail=energy*ETA+n*common*prime
    table=HERE/('activity.csv' if clocks=='edges' else 'power.csv')
    active=pick(table,layout=layout,pattern='random',corner='tt')
    quiet=pick(table,layout=layout,pattern='quiet',corner='tt')
    incr=float(active['incremental_pJ_bit'])*b['grouped_Gbit']
    idle=float(quiet['total_mW'])*g*.001
    assert np.all(n*b['trios']*137*6e-6<=dur)
    # Input capacitance at the external SRAM CLK and incremental SRAM Q load.
    # The Q sensitivity assumes the active TT controller at 1.2 V. Changing
    # SRAM tables alone is a stress test, not a complete voltage corner.
    edges=pick(HERE/'edges.csv',layout=layout,pattern='random')
    q_pJ=float(edges['q_rises'])/49152*q_load*.001*1.2**2
    q=q_pJ*b['grouped_Gbit']
    clk=banks*g*float(cap['clk_fF'])*1e-6*1.2**2/6
    if front!='goal':
        # Replace group-clock and stored/raw-bit goals only, including padding.
        # Freeze the gated interval to the earlier eligible non-issue gaps,
        # keep clocks on throughout additional activation fill time.
        a=profile(front)
        park,leakage,saved=sleep()
        on=a['analog_idle_mW']+a['digital_idle_mW']+a['strobe_mW']+1.2
        off=.45+leakage+park+1.2-saved
        s=schedule(model,g)
        eligible=t-n*(s['weight_ms']*size/model+s['dispatch_ms'])
        assert eligible.min()>0
        wake=n*(s['layers']+1)*8e-6
        dur=dur+wake
        diff=size*4.25*(137*(REFERENCE_ROM-.07)+138*(a['frame_pJ']+a['data_pJ']-.08))/136
        rail=rail+common*wake+n*diff+((on-1)*dur-(on-off)*eligible)*g*.001
    if before_local:
        # Feed alternate activation implementations before any local memory,
        # steering, SRAM pin or read-controller charge is applied.
        return b,dur,rail,n
    initial=rail.sum()
    rail=rail+n*(sram+q+incr)+dur*(idle+leak+clk)
    e=rail/ETA
    factor=1000/(ETA*dur.sum())
    total=e.sum()/dur.sum()
    rate=512000/dur.mean()
    peak=512000/dur
    allowance=(dur.sum()*ETA-rail.sum())/n.sum()
    return dict(model_B=model,groups=g,wires=32*g,layout=layout,clocks=clocks,SRAM=corner,
                Q_load_fF=q_load,front=front,macro_count=g*banks,reads_group_pass=reads,
                padded_B=size,grouped_Gbit=b['grouped_Gbit'],prior_mW=initial*factor,
                memory_mW=(n.sum()*sram+dur.sum()*leak)*factor,
                pins_mW=(n.sum()*q+dur.sum()*clk)*factor,
                controller_mW=(n.sum()*incr+dur.sum()*idle)*factor,
                input_W=total,mJ_token=e.mean()/512,aggregate_tps=rate,p05_tps=np.quantile(peak,.05),
                both100=int(((peak>=100)&(e<dur)).sum()),both150=int(((peak>=150)&(e<dur)).sum()),
                trials=len(n),room_rail_mJ_pass=allowance,MAC_room_pJ=allowance/(size*3),
                ROM_room_pJ=allowance/(size*4.25*137/136))


def sweep():
    for m,g in scenarios:
        for design in ('split16','raw8'):
            for front in ('goal','random','quantized'):
                yield evaluate(m,g,design,front=front)
            for corner in (HOT,LEAK):
                yield evaluate(m,g,design,corner=corner)
            for cap in (0,50):
                yield evaluate(m,g,design,q_load=cap)
            yield evaluate(m,g,design,clocks='timing')
        for design in ('flat','split8'):
            yield evaluate(m,g,design)


if __name__=='__main__':
    save(HERE/'budget.csv',list(sweep()))
