"""Bracket digital minimum and maximum clock-to-output times at TT."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import tempfile
from pathlib import Path
import join


def cases():
    # TT min=257.042 ps, max=409.139 ps. Use 257..410. Assumed +207 ps mux enable phase.
    for rate in (1,2):
        for phase in (250,300):
            for cq in (50,203):
                yield join.Job(rate,.8,'random',phase,cq,mode='delayed_sel')
        for cq in (257,410):
            yield join.Job(rate,.8,'random',300,cq,mode='direct_sel')
        for traffic in ('quantized','zero'):
            yield join.Job(rate,.8,traffic,250,203,mode='delayed_sel')
    # Heavy load and faster modes stress both end points.
    for rate,cap in ((2,3.2),(3,.8)):
        for cq in (50,203):
            yield join.Job(rate,cap,'random',250,cq,mode='delayed_sel')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path)
    p.add_argument('--workers',type=int,default=3)
    opt=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='hwm-handoff-') as tmp:
        cache=opt.models or Path(tmp)
        join.f.base.fetch(cache)
        with ThreadPoolExecutor(opt.workers) as pool:
            join.save('handoff.csv',list(pool.map(partial(join.run,cache=cache),cases())))
