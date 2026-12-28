"""Can the TT mux and clock tap delays stay unchanged at slow process?"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import tempfile
from pathlib import Path
import join


if __name__=='__main__':
    join.link.CORE=1.08
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path)
    p.add_argument('--workers',type=int,default=2)
    opt=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='hwm-fixed-') as tmp:
        cache=opt.models or Path(tmp)
        join.f.base.fetch(cache)
        # +207 ps tap. SS minimum and maximum 451..704 minus 207 ps.
        cases=[join.Job(1,.8,'random',phase,cq,mode='ss125',nbytes=8)
               for phase in (250,100) for cq in (244,497)]
        with ThreadPoolExecutor(opt.workers) as pool:
            join.save('fixed.csv',list(pool.map(partial(join.run,cache=cache),cases)))
