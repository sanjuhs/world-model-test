"""Reprice each aligned, serial-draft reply with explicit SRAM fill and read events."""
from pathlib import Path
from math import ceil
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from price import baseline
from system import rows,pick,save

def run(model,g,context='serial'):
    b,t,base,n=baseline(model,g,context)
    layers={8:32,14:48}[model]
    feed=pick('activation/physical/power.csv',build='repaired',corner='tt',load_fF=8,pattern='random')
    quiet=pick('activation/physical/power.csv',build='repaired',corner='tt',load_fF=8,pattern='quiet')
    idle=g*float(quiet['total_mW'])*.001
    logic=float(feed['incremental_pJ_read_bit'])*b['grouped_Gbit']
    common=.1+b['padded_B']*4.25*137/136/8*5/1024+g*.0016
    # The original source fill time is already in t. Write one identical
    # multicast word to every group simultaneously, no read/write overlap.
    src=int(round(b['vector_Mbit']*1e6))
    source_ms=src/(64e6*8)
    for mem in rows(HERE/'views.csv'):
        depth,width=map(int,mem['macro'].split('x'))
        for packed in ((True,False) if width==128 else (width==64,)):
            step=128 if packed else 96
            banks=ceil(step/width)
            payload=step if packed else 96
            assert src%payload==0 and b['group_B']*8%payload==0
            chunks=b['group_B']*8//payload
            macros=g*banks*ceil(chunks/depth)
            writes=src//payload
            reads=b['trios']*128*96//payload
            leak=macros*float(mem['enabled_uW'])*1e-6
            area=macros*float(mem['macro_um2'])*1e-6
            w=g*writes*banks*float(mem['write_pJ'])*1e-9
            r=g*reads*banks*float(mem['read_pJ'])*1e-9
            assert max(float(mem[k]) for k in ('read_period_ns','write_period_ns','clk_q_ns'))<6
            # Cold-start once at each projection. Time includes two prime
            # cycles even for the comparison without a 128 to 96 converter.
            prime_ms=(4*layers+1)*2*6e-6
            delta_ms=max(0,writes*6e-6-source_ms)+prime_ms
            duration=t+n*delta_ms
            cost=base*.90+n*(logic+w+r+common*delta_ms)+duration*(leak+idle)
            # Price the unimplemented logic separately at the same service rate.
            upper=(.9*duration.sum()-cost.sum())/n.sum()/b['grouped_Gbit']
            for control in (0.,.05):
                e=(cost+n*control*b['grouped_Gbit'])/.90
                yield dict(model_B=model,groups=g,macro=mem['macro'],corner=mem['corner'],
                           packed=int(packed),extra_pJ_bit=control,macros=macros,area_mm2=area,
                           parallel_banks=banks,fill_cycles=writes,read_cycles=reads,
                           source_ms=source_ms,fill_ms=writes*6e-6,added_ms_pass=delta_ms,
                           leakage_mW=leak*1000,read_mJ_pass=r,write_mJ_pass=w,
                           selector_mJ_pass=logic,selector_fixed_mW=idle*1000,
                           input_W=e.sum()/duration.sum(),mJ_token=e.mean()/512,
                           aggregate_tps=512000/duration.mean(),
                           both100=int(((duration<=5120)&(e<duration)).sum()),
                           ceiling_extra_pJ_bit=upper)

def sweep():
    for model,g in [(8,48),(8,52),(8,64),(14,96)]:
        yield from run(model,g)

if __name__=='__main__':
    save(HERE/'service.csv',list(sweep()))
