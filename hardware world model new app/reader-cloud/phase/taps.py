"""Open-loop clock phase cost and tuning sensitivity. No lock loop is inferred."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rom'))
import header
from header import base
import argparse,csv,tempfile,hashlib,subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
HERE=Path(__file__).resolve().parent

def build(corner,cap,voltage,temp):
    deck=[f'* Four phase clock delay line',
          f".lib '{base.LIB}' {corner}_mos_pre",f'.temp {temp}',
          '.options reltol=0.001 abstol=1p vntol=1u method=trap',
          '.subckt stage i o v', 'Xn o i 0 0 nm1p2_svt_lp w=360n l=60n mr=2',
          'Xp o i v v pm1p2_svt_lp w=720n l=60n mr=2','.ends stage',
          f'Vs rail 0 {voltage}',f'Vclk s0 0 PULSE(0 {voltage} 490p 20p 20p 980p 2n)']
    # Four non-inverting taps, four inverters per tap. Isolate external loads.
    for i in range(1,17):
        deck += [f'X{i} s{i-1} s{i} rail stage',f'C{i} s{i} 0 {cap:.3f}f']
        if not i%4:
            deck += [f'Xb{i} s{i} q{i} rail stage',f'Xc{i} q{i} p{i} rail stage',f'Ct{i} p{i} 0 12f']
    deck += ['Xdummy s16 qd rail stage','Cd qd 0 0.1f','.control','set wr_singlescale',
             'set numdgt=11','tran 3p 17n 0 3p',
             'wrdata wave.dat i(vs) v(s0) v(p4) v(p8) v(p12) v(p16)','quit','.endc','.end']
    return '\n'.join(deck)+'\n'


def run(x,cache):
    corner,cap,voltage,temp=x
    s=build(*x)
    with tempfile.TemporaryDirectory(prefix='hwm-tap-') as tmp:
        p=Path(tmp)
        base.prepare(cache,p)
        (p/'path.sp').write_text(s)
        t=subprocess.run(['ngspice','-b','path.sp'],cwd=tmp,capture_output=True,text=True,timeout=60)
        if t.returncode or not (p/'wave.dat').is_file():
            raise ValueError(t.stderr[-500:])
        w=np.loadtxt(p/'wave.dat')
    ps=w[:,0]*1e12
    power=-w[:,1]*voltage*1000
    interior=(ps>7000)&(ps<15000)
    axis=np.r_[7000,ps[interior],15000]
    integrate=getattr(np,'trapezoid',None) or np.trapz
    mw=integrate(np.interp(axis,ps,power),axis)/8000
    edges=[base.rising(ps,w[:,k]/voltage) for k in range(3,7)]
    phases=[e[(e>=9000)&(e<11000)] for e in edges]
    ok=all(len(e)==1 for e in phases)
    span=[None]*4
    err=None
    if ok:
        # Retain phase order. A harmonic with wrong tap spacing must not pass.
        times=np.array([p[0] for p in phases])
        span=np.diff(np.r_[times,times[0]])%2000
        err=max(abs(span-500))
    return dict(corner=corner,V=voltage,temp_C=temp,trim_fF=cap,power_mW=mw,
                **{f'interval_{i}_ps':v for i,v in enumerate(span)},
                worst_error_ps=err,within_20ps=int(ok and err<=20),sha256=hashlib.sha256(s.encode()).hexdigest())


def sweep(cache,n):
    result=[]
    with ThreadPoolExecutor(n) as pool:
        for cr,v,temp in [('tt',1.2,27),('ss',1.08,125)]:
            first=list(pool.map(partial(run,cache=cache),[(cr,i,v,temp) for i in range(1,45,2)]))
            result.extend(first)
            best=min(first,key=lambda r:r['worst_error_ps'] if r['worst_error_ps'] is not None else 1e6)
            fine=list(pool.map(partial(run,cache=cache),[(cr,round(best['trim_fF']+i/10,2),v,temp)
                for i in range(-12,13) if i and best['trim_fF']+i/10>0]))
            result.extend(fine)
            pick=min([best]+fine,key=lambda r:r['worst_error_ps'] if r['worst_error_ps'] is not None else 1e6)
            print(pick,flush=True)
            result.extend(pool.map(partial(run,cache=cache),[(cr,pick['trim_fF'],round(v*(1+dv),4),temp)
                for dv in (-.02,-.01,.01,.02)]))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    args=p.parse_args()
    base.fetch(args.models)
    header.save(HERE/'results.csv',sweep(args.models,args.workers))
