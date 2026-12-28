"""Check all assignments and compare one-scalar-per-cycle forward serialization."""
from pathlib import Path
from itertools import groupby
from math import ceil
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from order import plan
from network import CASES, assign, simulate, shapes, reference, save


def sweep():
    for m,g in CASES:
        for name,count,rows,cols in shapes(m):
            for variant,direction in [('original',1),('reverse',-1),('walk',1)]:
                layout=plan(rows,cols,g) if variant=='walk' else reference(rows,cols,g)
                paths=assign(rows,cols,g,layout,direction)
                trios=len(layout[0])
                largest=max(max(t for _,t,_ in p)-min(t for _,t,_ in p) for p in paths)
                slots=[len(list(groupby(seq,key=lambda v:v[1]))) for seq in layout]
                assert max(slots)<=2
                for period in (138,196):
                    out=simulate(paths,g,rows,trios,period=period,latency=1,offset=156)
                    yield dict(model_B=m,groups=g,projection=name,repeats=count,
                               variant=variant,direction=direction,period=period,trios=trios,
                               dummy_chunks=g*trios-ceil(rows/24)*(cols//512),
                               fill_writes=sum(slots)*96,skew_trios=largest,
                               local=out['peak_local_slots'],incoming=out['peak_incoming_slots'],
                               node=out['peak_per_node_slots'],all_nodes=out['global_peak_slots'],
                               tail_cycles=out['tail_cycles'],wait_cycles=out['max_wait_cycles'],
                               conflicts=out['scheduling_conflicts'])


def summarize(table):
    for m,g in CASES:
        for period in (138,196):
            for variant in ('original','reverse','walk'):
                parts=[r for r in table if (r['groups'],r['period'],r['variant'])==(g,period,variant)]
                assert len(parts)==5
                total=lambda key: sum(r[key]*r['repeats'] for r in parts)
                peak=lambda key: max(r[key] for r in parts)
                words=(peak('local')+peak('incoming'))*72*g
                yield dict(model_B=m,groups=g,period=period,variant=variant,
                           trios=total('trios'),dummy_chunks=total('dummy_chunks'),
                           fill_writes=total('fill_writes'),skew_trios=peak('skew_trios'),
                           local=peak('local'),incoming=peak('incoming'),node=peak('node'),
                           all_nodes=peak('all_nodes'),uniform_KiB_32=words*4/1024,
                           uniform_KiB_64=words*8/1024,
                           total_tail_cycles=total('tail_cycles'),wait_cycles=peak('wait_cycles'),
                           conflicts=total('conflicts'))


if __name__=='__main__':
    data=list(sweep())
    save(HERE/'projections.csv',data)
    save(HERE/'summary.csv',list(summarize(data)))
