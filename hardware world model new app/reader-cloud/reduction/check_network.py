"""Independent lifetime, identity and service checks on each stored transfer."""
from collections import defaultdict
from math import ceil
import csv
from network import HERE,layout,assign,simulate,shapes,CASES,save

def check(name,rows,cols,g,d):
    plan=layout(name,rows,cols,g)
    paths=assign(rows,cols,g,plan,d)
    period=offset=196
    info,trace=simulate(paths,g,rows,len(plan[0]),period=period,offset=offset,record=True,banked=True)
    live=defaultdict(list)
    buses=defaultdict(list)
    arrived={}
    taken=set()
    tag_windows=defaultdict(list)
    last=spills=stored=0
    for k,r,i,c,local,up,b,e in trace:
        assert (r,c) not in taken
        taken.add((r,c))
        assert plan[k][(local-offset)//period]==(r,c)
        width=24*min((rows-24*r+7)//8,3)
        assert e-b==width and b>=local and b>=up
        assert up==(-1 if i==0 else arrived[(r,i-1)][1])
        if i: assert k==(arrived[(r,i-1)][0]+d)%g
        arrived[r,i]=k,b+1
        tag_windows[k,r%4096].append((min(local,up) if i else local,e,r))
        buses[k,'output'].append((b,e))
        if i:
            buses[k,'input'].append((up,up+width))
            if up!=b:
                assert up+width<=b-2
                live[k].append((up,e))
                stored+=width
        if b>local+period-112:
            assert local+width<=b-2
            live[k].append((local,e))
            spills+=width
            buses[k,'serializer'].append((local,local+width))
        else:
            buses[k,'serializer'].append((b,e))
        if i==cols//512-1:last=max(last,e)
    assert len(taken)==ceil(rows/24)*(cols//512)
    assert last==info['cycles_end']
    assert spills==info['local_spill_scalars'] and stored==info['buffered_scalars']
    def overlaps(items):
        times=sorted(items)
        return sum(a[1]>b[0] for a,b in zip(times,times[1:]))
    assert not any(overlaps(items) for items in buses.values())
    # A tag is a timed validity check. Row decoding remains calendar-driven.
    tag_collisions=sum(overlaps(items) for items in tag_windows.values())
    assert tag_collisions==0
    assert max((max(sum(t<=s<u for t,u in items) for s,e in items)
               for items in live.values()),default=0)==info['reserved_macros_per_node']
    return dict(active_blocks=len(taken),scalar_ops=info['source_scalars']+info['merged_scalars'],
                delayed_words=stored,spilled_words=spills,cycles=last,tag_collisions=tag_collisions)

def sweep():
    for m,g in CASES:
        for name,d in [('ordered',1),('original',-1)]:
            for which,_,r,c in shapes(m):
                yield dict(model_B=m,groups=g,projection=which,layout=name,direction=d,
                           **check(name,r,c,g,d))

if __name__=='__main__':
    import sys
    checks=list(sweep())
    file=HERE/'checked.csv'
    if '--save' in sys.argv:
        save(file,checks)
    else:
        with file.open() as f: stored=list(csv.DictReader(f))
        assert [{k:str(v) for k,v in r.items()} for r in checks]==stored
    print(len(checks),'projection schedules verified')
