"""Replay dense verification with scheduled 65-bit ring traffic. Rail mJ and ms."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
STORE=HERE.parent/'activation/storage'
sys.path.insert(0,str(STORE/'issued'))
from player import finite,engine,CASES,TT,BRIDGE
from budget import ETA
from margins import profile
from gate import schedule
from system import save, pick

def cost(r,k):
    return float(r[k])

def hop(mode,load):
    return pick(HERE/'hop/power.csv',build='split',width=65,corner='tt',load_fF=load,mode=mode)

def packer(mode):
    return pick(HERE/'packer/power.csv',build='tree',corner='tt',load_fF=100,mode=mode)

def fold(mode):
    return pick(HERE/'join/power.csv',build='driver',load_fF=100,corner='tt',activity=mode)

@lru_cache(None)
def anchor(m,g,front,logic):
    # The prior pass assumed no reduction surcharge in this mode.
    b,dur,totals,n=finite(m,g,front=front,logic=logic,price=0,return_trials=True)
    work=pick(STORE/'ownership/budget.csv',model_B=m,groups=g,mode='ring',corner=TT)
    ctrl=pick(STORE/'issued/power.csv',build='early',corner='tt',pattern='quiet')
    static=.100+b['padded_B']*4.25*137/136/8*5/1024+g*.0016
    static+=.001*(cost(work,'leak_and_CLK_mW')+g*cost(ctrl,'total_mW'))
    if front!='goal':
        # Leave the old sleep interval alone. Pay fully active clocks
        # for the new drain time, including the short inter-trio gaps.
        a=profile(front)
        static+=.001*g*(a['analog_idle_mW']+a['digital_idle_mW']+a['strobe_mW']+1.2-1)
    if logic=='tap16':
        bridge=pick(BRIDGE,variant='retimed',corner='tt',activity='quiet')
        static+=.001*g*(9*cost(engine('quiet'),'total_mW')+cost(bridge,'total_mW')-.6)
    return b,dur,totals,n,work,static

def scenario(m,g,layout='ordered',front='goal',logic='goal',load=200,merger='merge',
             packing='macros',q=56,trials=False):
    # Under 'goal', reallocate the original 0.20 pJ/MAC to local
    # arithmetic, handoff, folding and serialization only. All ring costs
    # appear exactly once. With tap16 the explicit blocks replace this fee.
    assert layout in ('ordered','original') and merger in ('merge','small','quarter')
    assert packing in ('macros','uniform_macros','unrotated_macros')
    b,dur,totals,n,work,static=anchor(m,g,front,logic)
    d=1 if layout=='ordered' else -1
    settings=dict(model_B=m,groups=g,layout=layout,direction=d,period=196,latency=1,offset=196,banked=1)
    r=pick(HERE/'passes.csv',**settings)
    banks=pick(HERE/'banks/summary.csv',**settings)
    for field in ('buffered_scalars','spill_scalars','tail_cycles'):
        assert banks[field]==r[field]
    assert int(r['trios'])==b['trios']
    # The synthetic head is the only projection with a partial
    # eight-row stripe. Its dummy tail reaches all participating nodes.
    width={8:4096,14:5120}[m]
    extra=3*{8:3,14:1}[m]*(width//512-1)
    assert (int(r['merged_scalars'])-extra)*4==int(work['ring_byte_hops'])
    copies=int(banks[packing])
    trans=int(banks['reads'])
    assert trans==int(banks['writes'])==int(r['buffered_scalars'])+int(r['spill_scalars'])
    mem=pick(STORE/'views.csv',macro='256x128',corner=TT)
    pin=pick(STORE/'controller/limits/limits.csv',corner=TT,clk_slew_ps=100,input_slew_ps=100,q_load_fF=20)
    # At each fill write there is a possible write-through transition.
    # We assume one expected rising edge per four bits/operation. Charge
    # the same load for buffer reads and writes. Use the full physical
    # 128 pins including unused word bits as a stress.
    launch=128*.25*1.2**2*q*1e-3
    fill=int(r['fill_writes'])
    write_delta=(fill-int(work['writes']))*cost(mem,'write_pJ')*1e-9
    fill_Q=fill*launch*1e-9
    ram=trans*(cost(mem,'read_pJ')+cost(mem,'write_pJ')+2*launch)*1e-9
    bank_W=copies*(cost(mem,'enabled_uW')+cost(pin,'clk_fF')*1.2**2/6)*1e-6
    hop_W=g*cost(hop('quiet',load),'total_mW')*.001
    ring=(int(r['merged_scalars'])*cost(hop(merger,load),'increment_pJ')+
          int(r['source_scalars'])*cost(hop('inject',load),'increment_pJ'))*1e-9
    # A loaded output also pays on the terminal step. There is no second
    # C*V^2 for the ring or SRAM-input wires inside its assigned load.
    fold_mJ=fold_W=packer_mJ=packer_W=0.
    if logic=='tap16':
        fold_mJ=b['padded_B']*3*cost(fold(front),'incremental_pJ_MAC')
        fold_W=g*9*cost(fold('quiet'),'total_mW')*.001
        # Include every padded group and use random skewed activity for
        # both traces. Sign-extended 60-bit samples are charged at source.
        packer_mJ=g*b['trios']*cost(packer('random'),'increment_pJ')*1e-9
        packer_W=g*cost(packer('quiet'),'total_mW')*.001
    # Keep earlier acquisition and fill barriers. Drain serially at each
    # projection boundary. All background power continues through this time.
    earlier=schedule(m,g)['weight_ms']*b['padded_B']/m
    added=(b['trios']*196+int(r['tail_cycles']))*6e-6-earlier
    assert added>=0
    elapsed=dur+n*added
    base=totals+static*n*added
    conversion=1000/elapsed.sum()/ETA
    storage=n*ram+elapsed*bank_W
    network=n*ring+elapsed*hop_W
    folding=n*fold_mJ+elapsed*fold_W
    serialize=n*packer_mJ+elapsed*packer_W
    fill_change=n*(write_delta+fill_Q)
    rails=base+storage+network+folding+fill_change+serialize
    power_static=static+bank_W+hop_W+fold_W+packer_W
    if trials:
        return elapsed,rails,n,power_static
    energy=rails/ETA
    rate=512000/elapsed
    input_W=energy.sum()/elapsed.sum()
    valid=all(int(pick(HERE/'hop/timing.csv',build='split',width=65,corner=c,
                        load_fF=load)['timing_ok']) for c in ('tt','ss','ff'))
    output=dict(model_B=m,groups=g,layout=layout,front=front,local=logic,load_fF=load,merge_activity=merger,
                bank_layout=packing,extra_Q_fF=q,hop_primary_screen=int(valid),macros=copies,
                buffer_mm2=copies*cost(mem,'macro_um2')*1e-6,extra_ms_pass=added,
                prior_mW=base.sum()*conversion,fill_write_delta_mW=n.sum()*write_delta*conversion,
                fill_through_mW=n.sum()*fill_Q*conversion,buffers_mW=storage.sum()*conversion,
                ring_mW=network.sum()*conversion,fold_mW=folding.sum()*conversion,
                packer_mW=serialize.sum()*conversion,background_W=power_static/ETA,aggregate_tps=512000/elapsed.mean(),p05_tps=np.quantile(rate,.05),
                input_W=input_W,mJ_token=energy.mean()/512,both100=int(((rate>=100)&(energy<elapsed)).sum()),
                both150=int(((rate>=150)&(energy<elapsed)).sum()),
                rail_room_mJ_pass=(ETA*elapsed.sum()-rails.sum())/n.sum())
    # Deadline pacing charges fully running background clocks throughout
    # added gaps. Misses are left at their actual completion times.
    for target in (100,150):
        deadline=512000/target
        delay=np.maximum(0,deadline-elapsed)
        new=(rails+power_static*delay)/ETA
        output.update({f'paced_{target}_W':new.sum()/(elapsed+delay).sum(),
                       f'on_time_{target}':int((elapsed<=deadline).sum()),
                       f'joint_paced_{target}':int(((elapsed<=deadline)&(new<deadline)).sum())})
    return output

def sweep():
    for m,g in CASES:
        for layout in ('ordered','original'):
            for load in (100,200,400):
                yield scenario(m,g,layout,load=load)
            for mode in ('small','quarter'):
                yield scenario(m,g,layout,merger=mode)
            for q in (0,150):
                yield scenario(m,g,layout,q=q)
            yield scenario(m,g,layout,packing='uniform_macros')
            for front in ('quantized','random'):
                for logic in ('goal','tap16'):
                    yield scenario(m,g,layout,front,logic)

if __name__=='__main__':
    save(HERE/'system_cost.csv',list(sweep()))
