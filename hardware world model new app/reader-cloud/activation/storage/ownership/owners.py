"""Exact 24-row by 512-column assignments and SRAM sensitivity for packed readers."""
from functools import lru_cache
from math import ceil, gcd
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CTRL = HERE.parent/'controller'
sys.path.insert(0,str(CTRL))
from budget import basecase, evaluate, TT, HOT, ETA
from system import pick, save

CASES = [(8,g) for g in (48,56,64,72,84)] + [(14,96)]
MODES = ('broadcast','cyclic','columns','ring')


def shapes(model):
    L,w,f = {8:(32,4096,14336),14:(48,5120,13824)}[model]
    sections = [('qkv', w+2048, w), ('out',w,w), ('gate_up',2*f,w), ('down',w,f)]
    for name,r,c in sections:
        yield name,L,r,c
    left = model*10**9-L*sum(r*c for _,r,c in sections)
    assert left%w == 0
    yield 'head',1,left//w,w


def mapping(r,q,g,mode):
    """Each item is a group list of (row stripe, global column) in time order."""
    total = r*q
    T = ceil(total/g)
    assert g>=q and total>=g and 0<T<4096
    if mode in ('broadcast','cyclic'):
        # Keep the original legal wrap-around address even for dummy chunks.
        return [[divmod(t*g+k,q) for t in range(T)] for k in range(g)]
    assert mode in ('columns','ring')
    intervals = [(k*total//g,(k+1)*total//g) for k in range(g)]
    if mode=='ring':
        # Place adjacent starts together. At the one ambiguous start, put
        # short intervals before long ones so live contributors form a suffix.
        intervals.sort(key=lambda ab:(ab[0]%r,ab[1]-ab[0],ab[0]))
    plan = []
    for a,b in intervals:
        seq = [(i%r,i//r) for i in range(a,b)]
        assert 1<=len(seq)<=T and len(seq)>=T-1
        if len(seq)<T:
            seq.append((r,seq[-1][1]))  # zero weights, suppress all outputs
        plan.append(seq)
    return plan


def ring_length(groups,g):
    """Fewest links to connect all contributors on a bidirectional ring."""
    order = sorted(groups)
    gaps = [b-a for a,b in zip(order,order[1:]+[order[0]+g])]
    return g-max(gaps)


def projection(model,g,name,layers,rows,cols,mode):
    r,q=ceil(rows/24),cols//512
    assert cols==512*q
    plan=mapping(r,q,g,mode)
    T=ceil(r*q/g)
    owners=[{} for _ in range(r)]
    slots=[]; descriptors=[]
    changes=0
    for k,seq in enumerate(plan):
        assert len(seq)==T
        columns=[col for row,col in seq]
        local=list(range(q)) if mode=='broadcast' else sorted(set(columns))
        slots.append(len(local))
        # The broadcast traverses all columns, writes only selected destinations.
        if mode=='cyclic':
            assert len(local)==min(T,q//gcd(q,g))
        if mode in ('ring','columns'):
            assert len(local)<=2 and columns==sorted(columns)
            switch=columns.count(local[0]) if len(local)==2 else 0
            if mode=='ring':
                descriptors.append(dict(model_B=model,groups=g,projection=name,group_id=k,trios=T,
                    col0=local[0],col1=local[-1] if switch else -1,switch_at=switch,
                    row0=seq[0][0],row_blocks=r,live_trios=sum(row<r for row,col in seq),
                    rows=rows,cols=cols))
        prior=None
        for t,(row,col) in enumerate(seq):
            assert 0<=col<q
            slot=local.index(col)
            if mode in ('ring','columns'):
                assert slot==int(0<switch<=t) and 96*slot+95<256
            changes+=int(prior is not None and slot!=prior)
            prior=slot
            if row<r:
                assert col not in owners[row]
                owners[row][col]=(k,t)
    # All row contributions must be accounted for. Aggregate three positions
    # after local summation. Do not price inactive rows as network payloads.
    minimum=ring_bytes=max_skew=valid_weights=0
    live=[0]*(T+1)
    for row,assigned in enumerate(owners):
        assert set(assigned)==set(range(q))
        groups,times=zip(*assigned.values())
        assert len(set(groups))==q
        length=ring_length(groups,g)
        if mode!='columns':
            assert length==q-1
        valid=min(24,rows-row*24)
        valid_weights+=valid*q*512
        size=valid*3*4
        minimum+=(q-1)*size
        ring_bytes+=length*size
        first,last=min(times),max(times)
        max_skew=max(max_skew,last-first)
        live[first]+=size
        live[last]-=size
    assert valid_weights==rows*cols
    current=peak=0
    for n in live:
        current+=n
        peak=max(current,peak)
    assert current==0
    return dict(model_B=model,groups=g,mode=mode,projection=name,repeats=layers,
                rows=rows,cols=cols,chunks=q,trios=T,live_chunks=r*q,
                dummy_chunks=g*T-r*q,padded_weights=g*T*24*512-valid_weights,
                max_slots=max(slots),single_slot_groups=slots.count(1),slot_changes=changes,
                fill_cycles=96*q,writes=96*sum(slots),reads=96*g*T,
                min_reduce_B=minimum,ring_byte_hops=ring_bytes,skew_trios=max_skew,
                pending_partial_B=peak),descriptors


@lru_cache(None)
def anchor(m,g,corner):
    return evaluate(m,g,corner=corner)


def price(model,g,mode,rows,corner):
    def total(key):
        return sum(x[key]*x['repeats'] for x in rows)
    baseline,t,e,n=basecase(model,g)
    ref=anchor(model,g,corner)
    mem=pick(HERE.parent/'views.csv',macro='256x128',corner=corner)
    cap=pick(CTRL/'limits/limits.csv',corner=corner,clk_slew_ps=100,input_slew_ps=100,q_load_fF=20)
    slots=max(x['max_slots'] for x in rows)
    banks=ceil(96*slots/256)
    macros=g*banks
    full=g*11
    assert total('trios')==baseline['trios']
    assert total('reads')==ref['reads_group_pass']*g
    assert total('fill_cycles')*128==round(baseline['vector_Mbit']*1e6)
    assert total('padded_weights')==round((baseline['padded_B']-model)*1e9)
    writes=total('writes')
    freq=n.mean()*ref['aggregate_tps']/512
    write_mJ=writes*float(mem['write_pJ'])*1e-9
    save_write_mJ=(g*total('fill_cycles')-writes)*float(mem['write_pJ'])*1e-9
    # fF * V² / ns -> µW. Only the input pin of each clock is included.
    per_macro_W=(float(mem['enabled_uW'])+float(cap['clk_fF'])*1.2**2/6)*1e-6
    saved=(save_write_mJ*freq/1000+(full-macros)*per_macro_W)/ETA
    projected=ref['input_W']-saved
    transfers=total('ring_byte_hops')
    # The original MAC goal already includes reduction. A per-hop cost is
    # incremental only when the current arithmetic budget fails to cover it.
    W_per_pJ=transfers*8*freq*1e-12/ETA
    return dict(model_B=model,groups=g,mode=mode,corner=corner,
        trios=total('trios'),padded_weights=total('padded_weights'),dummy_chunks=total('dummy_chunks'),
        slots_per_group=slots,banks_per_group=banks,macros=macros,
        SRAM_mm2=macros*float(mem['macro_um2'])*1e-6,
        fill_cycles=total('fill_cycles'),fill_ms=total('fill_cycles')*6e-6,
        reads=total('reads'),writes=writes,read_mJ=total('reads')*float(mem['read_pJ'])*1e-9,
        write_mJ=write_mJ,leak_and_CLK_mW=macros*per_macro_W*1000,
        min_reduce_B=total('min_reduce_B'),ring_byte_hops=transfers,
        peak_pending_partial_B=max(x['pending_partial_B'] for x in rows),
        max_skew_trios=max(x['skew_trios'] for x in rows),
        passes_s=freq,reduction_GBs=total('min_reduce_B')*freq/1e9,
        ring_GB_hops_s=transfers*freq/1e9,
        tps=ref['aggregate_tps'],prior_input_W=ref['input_W'],saved_input_mW=1000*saved,
        projected_input_W=projected,plus_0p2pJ_hop_W=projected+.2*W_per_pJ,
        extra_pJ_bit_hop_ceiling=(1-projected)/W_per_pJ)


def sweep():
    details=[]; table=[]; descriptors=[]
    for m,g in CASES:
        for mode in MODES:
            work=[]
            for shape in shapes(m):
                result,desc=projection(m,g,*shape,mode)
                work.append(result)
                descriptors.extend(desc)
            details.extend(work)
            table.extend(price(m,g,mode,work,c) for c in (TT,HOT))
    return {'projections.csv':details,'budget.csv':table,'descriptors.csv':descriptors}


if __name__=='__main__':
    for file,values in sweep().items():
        save(HERE/file,values)
        print(file,len(values))
