"""Offline placement of whole packets in three-slot, single-port SRAMs."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from network import assign, simulate, layout as arrange, save, shapes, CASES

PERIOD=196
OFFSET=196
CONFIGS=(('ordered',1), ('original',-1))


@dataclass(frozen=True)
class Packet:
    row: int
    source: str
    write: int
    read: int
    width: int

    @property
    def end(self):
        return self.read+self.width


def requests(schedule,g):
    jobs=[[] for _ in range(g)]
    for k,row,i,col,local,up,begin,stop in schedule:
        width=stop-begin
        if begin>local+PERIOD-112:
            jobs[k].append(Packet(row,'local',local,begin-2,width))
        if 0<=up<begin:
            jobs[k].append(Packet(row,'incoming',up,begin-2,width))
    for seq in jobs:
        for p in seq:
            assert 0<p.width<=72 and p.write+p.width<=p.read
    return jobs


def bound(jobs):
    def peak(ranges):
        events=defaultdict(int)
        for a,b in ranges:
            events[a]+=1
            events[b]-=1
        count=high=0
        for t in sorted(events):
            count+=events[t]
            high=max(high,count)
        assert count==0
        return high
    storage=peak((x.write,x.end) for x in jobs)
    ports=peak((a,a+x.width) for x in jobs for a in (x.write,x.read))
    return max(ceil(storage/3),ports)


def place(jobs):
    """Deterministic first fit on requests sorted by arrival.

    Occupancy ends on the first edge after the last read command. Read data
    returning two edges later is external to the SRAM slot.
    """
    active=[]
    result=[]
    for p in sorted(jobs,key=lambda x:(x.write,x.read,x.source,x.row)):
        for bank,busy in enumerate(active):
            live=[(s,q) for s,q in busy if q.end>p.write]
            active[bank]=live
            if len(live)>=3:
                continue
            # Prior writes start no later than this one. A still-live prior
            # read can collide with either the new write or the new read.
            if any(q.write+q.width>p.write or q.read<p.write+p.width or
                   (p.read<q.end and q.read<p.end) for s,q in live):
                continue
            slot=min({0,1,2}-{s for s,q in live})
            break
        else:
            bank=len(active)
            active.append([])
            slot=0
        active[bank].append((slot,p))
        result.append((bank,slot,p))
    return len(active),result


def verify(assigned,n):
    """Replay transactions in pin order, independently of the placement scan."""
    events=[[] for _ in range(n)]
    for b,s,p in assigned:
        assert 0<=b<n and 0<=s<3 and 72*s+p.width<=256
        events[b].extend(((p.write,0,s,p),(p.read,1,s,p)))
    for table in events:
        held={}
        free=0
        for start,read,slot,p in sorted(table,key=lambda x:x[0]):
            assert start>=free, 'two operations on one SRAM port'
            free=start+p.width
            if read:
                assert held.pop(slot)==p, 'read before write or tag conflict'
            else:
                assert slot not in held, 'live slot overwritten'
                held[slot]=p
        assert not held


def projection(rows,cols,g,layout,direction):
    plan=arrange(layout,rows,cols,g)
    routes=assign(rows,cols,g,plan,direction)
    totals,schedule=simulate(routes,g,rows,len(plan[0]),period=PERIOD,latency=1,
                             offset=OFFSET,record=True,banked=True)
    jobs=requests(schedule,g)
    assert sum(p.width for seq in jobs for p in seq if p.source=='local')==totals['local_spill_scalars']
    assert sum(p.width for seq in jobs for p in seq if p.source=='incoming')==totals['buffered_scalars']
    return totals,jobs


def rotate(values,amount):
    """Logical node k is physical node (k+amount) modulo G."""
    return values[-amount:]+values[:-amount]


def envelope(values):
    return list(map(max,zip(*values)))


def align(vectors):
    """Overlay each complete projection on the ring without changing routes."""
    g=len(vectors[0])
    turns=[0]*len(vectors)
    peak=envelope(vectors)
    lower=max(map(sum,vectors))
    # Start with every projection in place. Accept strict total improvements.
    # Keep one reference projection fixed to remove global rotation symmetry.
    anchor=max(range(len(vectors)),key=lambda i:sum(vectors[i]))
    order=[k for k in range(len(vectors)) if k!=anchor]
    for _ in range(5):
        changed=False
        for k in order:
            others=envelope([rotate(vectors[j],a) for j,a in enumerate(turns) if j!=k])
            for amount in range(g):
                candidate=envelope([others,rotate(vectors[k],amount)])
                if sum(candidate)<sum(peak):
                    peak,turns[k],changed=candidate,amount,True
                    if sum(peak)==lower:
                        return peak,turns
        if not changed:
            break
    return peak,turns


@lru_cache(None)
def solve(model_B,groups,layout,direction):
    assert (layout,direction) in CONFIGS
    base=dict(model_B=model_B,groups=groups,layout=layout,direction=direction)
    info=[]
    sizes=[]
    lower=[]
    for name,reps,rows,cols in shapes(model_B):
        data,jobs=projection(rows,cols,groups,layout,direction)
        counts=[]
        for seq in jobs:
            n,out=place(seq)
            verify(out,n)
            counts.append(n)
        bounds=[bound(seq) for seq in jobs]
        assert all(a>=b for a,b in zip(counts,bounds))
        sizes.append(counts)
        lower.append(bounds)
        info.append(dict(**base,projection=name,repeats=reps,node_sum=sum(counts),
                    node_max=max(counts),lower_bound=sum(bounds),buffered_scalars=data['buffered_scalars'],
                    spill_scalars=data['local_spill_scalars'],tail_cycles=data['tail_cycles']))
    peak,turns=align(sizes)
    rotated=[rotate(seq,t) for seq,t in zip(sizes,turns)]
    assert peak==envelope(rotated)
    for r,t in zip(info,turns):
        r['rotate_by']=t
    def total(key):
        return sum(r[key]*r['repeats'] for r in info)
    incoming,spills=total('buffered_scalars'),total('spill_scalars')
    summary=dict(**base,period=PERIOD,latency=1,offset=OFFSET,banked=1,
                 macros=sum(peak),unrotated_macros=sum(envelope(sizes)),uniform_macros=groups*max(peak),
                 max_node_macros=max(peak),buffered_scalars=incoming,spill_scalars=spills,
                 reads=incoming+spills,writes=incoming+spills,tail_cycles=total('tail_cycles'))
    nodes=[dict(**base,node=i,macros=peak[i],**{s['projection']:v[i] for s,v in zip(info,rotated)})
           for i in range(groups)]
    return summary,info,nodes


def design(model_B,groups,layout,direction):
    return solve(model_B,groups,layout,direction)[0].copy()


def tables():
    data={'summary.csv':[],'projections.csv':[],'nodes.csv':[]}
    for m,g in CASES:
        for layout,direction in CONFIGS:
            item,info,nodes=solve(m,g,layout,direction)
            data['summary.csv'].append(item)
            data['projections.csv'].extend(info)
            data['nodes.csv'].extend(nodes)
    return data


if __name__=='__main__':
    for name,records in tables().items():
        save(HERE/name,records)
        print(name,len(records))
