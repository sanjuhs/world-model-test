"""Static three-position issue calendars with complete 72-slot serializer reservations."""
from pathlib import Path
from collections import defaultdict
from math import ceil
from heapq import heappush,heappop,heapify
from itertools import groupby
import csv,io,sys
from concurrent.futures import ProcessPoolExecutor
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'reduction'))
from network import layout as arrange,assign,shapes,CASES
from banks.allocate import Packet,place,verify,bound,envelope,align,rotate

PERIODS=(138,150,160,163,180,196)
OFFSET=196
CONFIGS=[(m,g,'ordered',1) for m,g in CASES]+[(8,g,'original',-1) for g in (48,56,64,72)]

def peak(intervals):
    events=defaultdict(int)
    for a,b in intervals:
        events[a]+=1
        events[b]-=1
    count=high=0
    for t in sorted(events):
        count+=events[t]
        high=max(count,high)
    assert count==0
    return high

def calendar(routes,g,rows,T,P,guard):
    """Issue by FIFO readiness. Incoming writes must finish before first read."""
    limit=min(92,P-72-guard)
    ready=[(path[0][1]*P+OFFSET,r,0,-1) for r,path in enumerate(routes)]
    heapify(ready)
    free=[0]*g
    while ready:
        due,r,i,up=heappop(ready)
        k,t,c=routes[r][i]
        local=t*P+OFFSET
        width=24*min(3,ceil((rows-r*24)/8))
        start=max(due,free[k])
        if i and start>up:start=max(start,up+width+2)
        if start-local>limit:
            if i and start<local+width+2:start=max(start,up+width+2)
            start=max(start,local+width+2)
        end=start+width
        free[k]=end
        yield k,r,i,c,local,up,start,end
        if i+1<len(routes[r]):
            down=routes[r][i+1][1]*P+OFFSET
            heappush(ready,(max(start+1,down),r,i+1,start+1))

def projection(R,C,g,name,d,P,guard):
    q=C//512
    rows=ceil(R/24)
    T=ceil(rows*q/g)
    plan=arrange(name,R,C,g)
    paths=assign(R,C,g,plan,d)
    assert 0<T<4096
    slots=[]
    dummy=0
    for seq in plan:
        runs=[x for x,_ in groupby(c for _,c in seq)]
        slots.append(len(runs))
        assert len(set(runs))==len(runs)<=2 and 96*len(runs)<=256
        assert all(r<rows for r,c in seq[:-1])
        dummy+=int(seq[-1][0]==rows)
    assert dummy==T*g-rows*q
    tasks=[[] for _ in range(g)]
    local_busy=[[] for _ in range(g)]
    input_busy=[[] for _ in range(g)]
    output_busy=[[] for _ in range(g)]
    live_tags=defaultdict(list)
    terminals=[]
    taken=set()
    last={}
    max_wait=spills=buffered=starts=merges=queue=0
    max_dwell=22
    last_pack=OFFSET+(T-1)*P+72
    for k,r,i,c,local,up,a,b in calendar(paths,g,R,T,P,guard):
        width=b-a
        assert width in (24,48,72) and a>=max(local,up)
        assert plan[k][(local-OFFSET)//P]==(r,c)
        assert (r,c) not in taken
        taken.add((r,c))
        queue+=int(a>max(local,up))
        if i:
            assert last[r]==((k-d)%g,up,i-1)
            input_busy[k].append((up,up+width))
            merges+=width
            if a!=up:
                tasks[k].append(Packet(r,'incoming',up,a-2,width))
                buffered+=width
        else:
            assert up==-1
            starts+=width
        last[r]=(k,a+1,i)
        output_busy[k].append((a,b))
        live_tags[k,r%4096].append((min(local,up) if i else local,b))
        if a-local>min(92,P-72-guard):
            tasks[k].append(Packet(r,'local',local,a-2,width))
            spills+=width
            launch=local
        else:
            launch=a
        wait=launch-local
        max_wait=max(max_wait,wait)
        max_dwell=max(max_dwell,22+wait)
        assert 22+wait<=min(114,P-82) and wait+72+guard<=P
        local_busy[k].append((launch,launch+72))
        last_pack=max(last_pack,launch+72)
        if i==q-1:terminals.append((a+1,b+1))
    assert len(taken)==rows*q and len(terminals)==rows
    assert starts==3*ceil(R/8)*8 and merges==starts*(q-1)
    for group in (input_busy,output_busy,local_busy,live_tags.values()):
        for intervals in group:
            intervals.sort()
            assert all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:]))
    # Check the actual independent single-port commands and reconverging paths.
    counts=[]
    port_peak=live_peak=0
    for seq in tasks:
        for x in seq:assert x.write+x.width<=x.read
        n,bank_map=place(seq)
        verify(bank_map,n)
        assert n>=bound(seq)
        counts.append(n)
        port_peak=max(port_peak,peak((t,t+x.width) for x in seq for t in (x.write,x.read)))
        live_peak=max(live_peak,peak((x.write,x.end) for x in seq))
    assert sum(x.width for seq in tasks for x in seq)==buffered+spills
    free=0
    wait=0
    for a,b in sorted(terminals):
        wait=max(wait,free-a)
        free=max(free,a)+b-a
    budget=T*P
    useful=max(b for _,b in terminals)-1
    end=max(budget,last_pack,useful)
    single=max(end,free-1)
    return dict(rows=R,cols=C,trios=T,cycles_budget=budget,tail_cycles=end-budget,
        useful_tail_cycles=max(0,useful-budget),single_sink_tail_cycles=single-budget,
        source_scalars=starts,merged_scalars=merges,buffered_scalars=buffered,
        spill_scalars=spills,reads=spills+buffered,writes=spills+buffered,
        queued_bursts=queue,bursts=rows*q,dummy_chunks=dummy,
        logical_weights=R*C,padded_weights=T*g*24*512,fill_cycles=q*96,fill_writes=sum(slots)*96,
        activation_reads=T*g*96,activation_macros=g,max_slots=max(slots),
        pack_wait=max_wait,max_dwell=max_dwell,dwell_spare=min(114,P-82)-max_dwell,
        node_peak_ports=port_peak,node_peak_live=live_peak,sink_ports=peak(terminals),
        single_sink_wait=wait,node_max=max(counts),node_sum=sum(counts)),counts

def run(args):
    m,g,layout,d,P,guard=args
    base=dict(model_B=m,groups=g,layout=layout,direction=d,period=P,guard=guard,offset=196,latency=1,banked=1)
    data=[]
    costs=[]
    for name,n,r,c in shapes(m):
        item,counts=projection(r,c,g,layout,d,P,guard)
        data.append(dict(**base,projection=name,repeats=n,**item))
        costs.append(counts)
    high,turns=align(costs)
    assert high==envelope([rotate(x,a) for x,a in zip(costs,turns)])
    for row,turn in zip(data,turns):row['rotate_by']=turn
    out=base.copy()
    for key in ('trios cycles_budget tail_cycles useful_tail_cycles single_sink_tail_cycles source_scalars '
                'merged_scalars buffered_scalars spill_scalars reads writes queued_bursts bursts dummy_chunks '
                'logical_weights padded_weights fill_cycles fill_writes activation_reads').split():
        out[key]=sum(x[key]*x['repeats'] for x in data)
    for key in 'activation_macros max_slots pack_wait max_dwell node_peak_ports node_peak_live sink_ports single_sink_wait'.split():
        out[key]=max(x[key] for x in data)
    assert out['logical_weights']==int(m*1e9)
    out.update(dwell_spare=min(114,P-82)-out['max_dwell'],macros=sum(high),max_node_macros=max(high),
        uniform_macros=g*max(high),unrotated_macros=sum(envelope(costs)))
    out['total_cycles']=out['fill_cycles']+out['cycles_budget']+out['tail_cycles']
    out['dense_ms']=round(out['total_cycles']*6e-6,6)
    out['passes_s']=round(1e9/(6*out['total_cycles']),6)
    return out,data

def save(name,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    p=src/(name+'.csv')
    if '--save' in sys.argv:p.write_text(buf.getvalue())
    else:assert p.read_text()==buf.getvalue()
    print(name,len(rows))

if __name__=='__main__':
    configs=[(*settings,P,guard) for settings in CONFIGS for P in PERIODS for guard in (40,32)]
    with ProcessPoolExecutor(max_workers=4) as workers:
        runs=list(workers.map(run,configs))
    save('passes',[x for x,y in runs])
    save('projections',[r for x,y in runs for r in y])
