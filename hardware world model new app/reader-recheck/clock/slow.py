"""Independent SS handoff at the same 1.08 V, 125 C as slow digital Liberty.
Run separately because the imported link module has a process-wide voltage.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import tempfile
from pathlib import Path
import join


def cases():
    # 401 ps mux tap. Outward-rounded 451..704 ps source arrivals.
    for phase in (0,150):
        for cq in (50,303):
            yield join.Job(1,.8,'random',phase,cq,mode='ss125',nbytes=4)


if __name__=='__main__':
    join.link.CORE=1.08
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path)
    p.add_argument('--workers',type=int,default=2)
    opt=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='hwm-slow-') as tmp:
        cache=opt.models or Path(tmp)
        join.f.base.fetch(cache)
        with ThreadPoolExecutor(opt.workers) as pool:
            join.save('slow.csv',list(pool.map(partial(join.run,cache=cache),cases())))
