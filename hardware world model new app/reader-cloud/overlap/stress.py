"""Repeat the high-current, reduced-supply screen for four groups and meter switch costs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import argparse
from pathlib import Path
from overlap import Case, CORNER, base, header, save, simulate


def settings():
    basecase = Case(name='shared_stress',groups=4,group_delay_ns=1,pre_ns=40,
                    VDD=1.188,read_factor=1.2)
    for c in (basecase, replace(basecase,R_mohm=20,L_nH=.15,C_nF=10,ESL_pH=5,ESR_mohm=8)):
        for width in (640,768,896,1024):
            for delay in (0,1):
                yield replace(c,parallel=width,group_delay_ns=delay)
        for step in (8,4):
            yield replace(c,parallel=896,step_ps=step,pulse_ns=.75)
        yield replace(c,parallel=896,step_ps=4)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    base.fetch(args.models)
    headers=[header.run((85,CORNER,n,10,2),args.models) for n in (512,640,768,896,1024)]
    save('width.csv',headers)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        result=[x[0] for x in pool.map(lambda c:simulate(c,args.models),settings())]
    save('stress.csv',result)
