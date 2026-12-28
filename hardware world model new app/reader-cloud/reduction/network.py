"""Schedule contiguous reductions with per-node serialization and explicit buffers."""
from pathlib import Path
from math import ceil
from heapq import heappop, heappush, heapify
from collections import defaultdict
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'activation/storage/ownership'))
from owners import shapes, mapping, CASES
from system import save

# One trio = three interleaved 4096-weight stripes with three target positions.
# 138 sustained steps include transmission overhead. Add a conservative local
# drain allowance following the last delivered weight, swept separately.
def assign(rows,cols,g,plan,direction):
    """Contiguous directed sources, each carrying its unique local time and column."""
    assert direction in (-1,1)
    R=ceil(rows/24)
    Q=cols//512
    T=ceil(R*Q/g)
    assert 0<Q<g and Q*512==cols and len(plan)==g
    send=[{} for _ in range(R)]
    for gid,items in enumerate(plan):
        assert len(items)==T
        for t,(r,c) in enumerate(items):
            assert 0<=r<=R and 0<=c<Q
            if r==R: continue
            assert gid not in send[r]
            send[r][gid]=(t,c)
    routes=[]
    for d in send:
        assert sorted(c for _,c in d.values())==list(range(Q))
        # A chain may wrap at the last physical group.
        start,=[k for k in d if (k-direction)%g not in d]
        path=[]
        for i in range(Q):
            k=(start+i*direction)%g
            t,c=d[k]
            path.append((k,t,c))
        routes.append(path)
    return routes

def highwater(events):
    """Count vector slots. An ending interval may be reused on that edge."""
    peak=live=0
    for _,delta in sorted(events):
        live+=delta
        peak=max(peak,live)
    assert live==0
    return peak

def simulate(routes,g,rows,T,period=196,latency=1,offset=156,record=False,banked=False):
    """FIFO at each port by first available clock, bypass aligned packets.

    Service is non-preemptive for a three-position block of up to 24 rows.
    A burst begins only after the complete local partial and first incoming
    scalar are available. No stalls within a burst. Each source can submit
    one new scalar per cycle. An output may begin before its burst is done.
    """
    assert period>=138 and latency>=1 and offset>=138
    n=len(routes)
    # Stripe-major, position-major packer. A partial final stripe
    # contains a gap within each position. Keep all eight row slots
    # to avoid assuming a free data compactor on the physical path.
    sent_rows=ceil(rows/8)*8 if banked else rows
    width=[3*min(24,sent_rows-24*r) for r in range(n)]
    available=[0]*g
    intervals=[[] for _ in range(g)]
    buffered=[[] for _ in range(g)]
    spills=[[] for _ in range(g)]
    spill_words=waits=0
    schedule=[]
    release=lambda t: t*period+offset
    ready=[(release(path[0][1]),r,0,-1) for r,path in enumerate(routes)]
    heapify(ready)
    runs=merges=starts=queuing=delay=staged=max_linger=finish=0
    ops=[0]*g
    end_at=[0]*n
    while ready:
        due,r,i,upstream=heappop(ready)
        path=routes[r]
        k,t,c=path[i]
        local=release(t)
        assert due==max(local,upstream)
        # FIFO by eligibility, with lower output block first on ties.
        begin=max(due,available[k])
        if banked and i and begin>upstream:
            # Finish the writes before the two-cycle read lookahead.
            waits+=int(begin<upstream+width[r]+2)
            begin=max(begin,upstream+width[r]+2)
        # The serializer must finish before capture for the next trio.
        # Reserve all 72 outputs and 40 cycles of capture lead.
        if banked and begin>local+period-112:
            # If a bypassed upstream burst is newly delayed, buffer it too.
            if begin<local+width[r]+2 and i:
                begin=max(begin,upstream+width[r]+2)
            begin=max(begin,local+width[r]+2)
            spills[k].extend(((local,1),(begin+width[r],-1)))
            spill_words+=width[r]
        stop=begin+width[r]
        available[k]=stop
        ops[k]+=width[r]
        runs+=1
        starts+=width[r]*(i==0)
        merges+=width[r]*(i>0)
        queuing+=begin>due
        delay=max(delay,begin-due)
        max_linger=max(max_linger,begin-local,begin-upstream if i else 0)
        # Reserve a complete local slot until last scalar consumed. A
        # delayed incoming packet occupies a separate slot through drain.
        intervals[k].extend(((local,1),(stop,-1)))
        if i and upstream<begin:
            buffered[k].extend(((upstream,1),(stop,-1)))
            staged+=width[r]
        if record:
            schedule.append((k,r,i,c,local,upstream,begin,stop))
        if i+1<len(path):
            arrival=begin+latency
            next_time=release(path[i+1][1])
            heappush(ready,(max(arrival,next_time),r,i+1,arrival))
        else:
            end_at[r]=stop-1+latency
            finish=max(finish,end_at[r])
    assert all(end_at)
    assert starts==sent_rows*3 and sum(ops)==merges+starts
    assert merges==sent_rows*3*(len(routes[0])-1)
    assert all(x<=T*72 for x in ops)
    # No double counting overlapping packet holds at the same node.
    local_peak=list(map(highwater,intervals))
    delayed_peak=list(map(highwater,buffered))
    global_peak=highwater([e for lists in (intervals,buffered) for events in lists for e in events])
    combined_peak=max(highwater(a+b) for a,b in zip(buffered,spills)) if banked else 0
    out=dict(banked=int(banked),SRAM_waits=waits,local_spill_scalars=spill_words,
             reserved_macros_per_node=combined_peak,trios=T,cycles_budget=T*period,cycles_end=finish,tail_cycles=max(0,finish-T*period),
             release_offset=offset,period=period,latency=latency,bursts=runs,
             source_scalars=starts,merged_scalars=merges,buffered_scalars=staged,
             scheduling_conflicts=queuing,longest_conflict_cycles=delay,max_wait_cycles=max_linger,
             peak_local_slots=max(local_peak),peak_incoming_slots=max(delayed_peak),
             peak_per_node_slots=max(a+b for a,b in zip(local_peak,delayed_peak)),
             global_peak_slots=global_peak,local_slot_sum=sum(local_peak),incoming_slot_sum=sum(delayed_peak),
             busiest_node_slots=max(ops),busiest_fraction=max(ops)/max(T*period,finish))
    return (out,schedule) if record else out

def reference(rows,cols,g):
    return mapping(ceil(rows/24),cols//512,g,'ring')

def layout(name,rows,cols,g):
    if name=='ordered':
        from order.order import plan
        return plan(rows,cols,g)
    if name=='original':
        return reference(rows,cols,g)
    if name=='cyclic':
        R=ceil(rows/24)
        return [[(min(R,r),c) for r,c in xs] for xs in mapping(R,cols//512,g,'cyclic')]
    raise ValueError(name)

def sweep(names=('original','ordered')):
    for m,g in CASES:
        for projection,count,rows,cols in shapes(m):
            for name in names:
                plan=layout(name,rows,cols,g)
                slots=[len(set(c for _,c in seq)) for seq in plan]
                assert max(slots)<=2
                for direction in (-1,1):
                    paths=assign(rows,cols,g,plan,direction)
                    # 196 = ceil(137 / 0.70) cycles of 6 ns. For local
                    # scale alignment, commit and collection, allow 58
                    # cycles after the last weight and stress both sides.
                    for period,latency,offset,banked in [(196,1,196,True),(196,2,196,True),
                            (138,1,196,True),(196,1,156,True),(196,1,236,True),(196,1,196,False)]:
                        yield dict(model_B=m,groups=g,projection=projection,repeats=count,rows=rows,cols=cols,
                                   layout=name,direction=direction,fill_writes=96*sum(slots),
                                   **simulate(paths,g,rows,len(plan[0]),period,latency,offset,banked=banked))

def summarize(records):
    groups=defaultdict(list)
    for r in records:
        key=tuple(r[k] for k in ('model_B','groups','layout','direction','period','latency','release_offset','banked'))
        groups[key].append(r)
    for (m,g,layout_name,direction,period,latency,offset,banked),vals in groups.items():
        assert len(vals)==5
        def total(k):return sum(r[k]*r['repeats'] for r in vals)
        def peak(k):return max(r[k] for r in vals)
        yield dict(model_B=m,groups=g,layout=layout_name,direction=direction,period=period,
                   latency=latency,offset=offset,banked=banked,fill_writes=total('fill_writes'),
                   spill_scalars=total('local_spill_scalars'),SRAM_waits=total('SRAM_waits'),
                   reserved_macros_per_node=peak('reserved_macros_per_node'),trios=total('trios'),tail_cycles=total('tail_cycles'),
                   tail_ms=total('tail_cycles')*6e-6,source_scalars=total('source_scalars'),
                   merged_scalars=total('merged_scalars'),buffered_scalars=total('buffered_scalars'),
                   conflicts=total('scheduling_conflicts'),max_wait=peak('max_wait_cycles'),
                   max_conflict=peak('longest_conflict_cycles'),busiest_fraction=peak('busiest_fraction'),
                   local_per_node=peak('peak_local_slots'),incoming_per_node=peak('peak_incoming_slots'),
                   all_live=peak('global_peak_slots'),uniform_65bit_KiB=g*(peak('peak_local_slots')+
                       peak('peak_incoming_slots'))*72*65/8192)

if __name__=='__main__':
    results=list(sweep())
    save(HERE/'routes.csv',results)
    save(HERE/'passes.csv',list(summarize(results)))
