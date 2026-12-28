"""Stop and resume a 500 MHz input on the existing ICsprout55 open delay line."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import taps
from taps import base

WAKE=32000  # ps. First new input crosses midrail 500 ps later.
CYCLES=12
TRIM={'tt':(42.7,1.2,27),'ss':(20.8,1.08,125)}

def cases():
    for corner in TRIM:
        for step in (3,1.5):
            yield corner,step,0,0
            for change in (-2,-1,1,2):
                for recover in (0,2,8):
                    yield corner,step,change,recover

def netlist(corner,step,change,recover):
    cap,v,temp=TRIM[corner]
    s=taps.build(corner,cap,v,temp)
    # Eight warm pulses, then eight full periods forced low, then twelve pulses.
    pulse=['0 0']
    for i in [*range(8),*range(16,16+CYCLES)]:
        pulse.extend(f'{2000*i+t}p {level}' for t,level in
                     ((490,0),(510,v),(1490,v),(1510,0)))
    clk='Vclk s0 0 PWL('+' '.join(pulse)+')'
    # The ideal input amplitude stays at nominal even when the tapped rail changes.
    level=v*(1+change/100)
    points=f'0 {v} 31980p {v} 32000p {level}'
    if recover:
        points+=f' {WAKE+recover*1000}p {v}'
    rail='Vs rail 0 PWL('+points+')'
    lines=s.splitlines()
    for i,t in enumerate(lines):
        if t.startswith('Vclk '): lines[i]=clk
        if t.startswith('Vs '): lines[i]=rail
        if t.startswith('tran '): lines[i]=f'tran {step}p 60n 0 {step}p'
        if t.startswith('wrdata '): lines[i]+=' v(rail)'
    return '\n'.join(lines)+'\n'

def assess(w,case,digest):
    corner,step,change,recover=case
    cap,v,temp=TRIM[corner]
    time=w[:,0]*1e12
    rail=w[:,-1]
    mw=-w[:,1]*rail*1000
    def avg(lo,hi):
        tt=np.r_[lo,time[(time>lo)&(time<hi)],hi]
        return np.trapezoid(np.interp(tt,time,mw),tt)/(hi-lo)
    taps_rise=[base.rising(time,w[:,k]/rail) for k in range(3,7)]
    if any(len(x)!=8+CYCLES for x in taps_rise):
        raise ValueError('missing or extra transition')
    # Match by input pulse, including the physical wrap p16 -> next p4.
    arr=np.array(taps_rise).T
    gaps=np.diff(np.column_stack([arr[:-1],arr[1:,0]]),axis=1)
    baseline=arr[6]-12500
    post=arr[8:]-np.arange(32500,32500+CYCLES*2000,2000)[:,None]
    errors=np.max(abs(gaps[8:]-500),axis=1)
    shifts=np.max(abs(post[:-1]-baseline),axis=1)
    good=(errors<=20)&(shifts<=20)
    failures=np.flatnonzero(~good)
    blank=0 if not len(failures) else int(failures[-1]+1)
    active=avg(6000,14000)
    off=avg(22000,30000)
    # Last pulse before stop crosses s0 at 14.5 ns. Use equivalent input
    # windows at onset and steady state. Report energy through tails separately.
    tail=avg(16000,22000)*6
    first=avg(WAKE,WAKE+6000)*6
    return dict(corner=corner,step_ps=step,offset_pct=change,recovery_ns=recover,
                V=v,temp_C=temp,trim_fF=cap,active_mW=active,stopped_uW=off*1000,
                tail_6ns_pJ=tail,first_6ns_pJ=first,restart_net_pJ=tail+first-6*(active+off),
                checked_intervals=len(errors),first_spacing_error_ps=errors[0],
                first_shift_ps=shifts[0],worst_spacing_ps=max(errors),worst_shift_ps=max(shifts),
                last_spacing_error_ps=errors[-1],last_shift_ps=shifts[-1],
                skip_cycles=blank if blank<len(errors) else -1,
                good_first=int(good[0]),good_last=int(good[-1]),deck_sha256=digest)

def run(case,cache):
    deck=netlist(*case)
    with tempfile.TemporaryDirectory(prefix='hwm-phase-stop-') as d:
        path=Path(d)
        base.prepare(cache,path)
        (path/'delay.sp').write_text(deck)
        sim=subprocess.run(['ngspice','-b','delay.sp'],cwd=d,capture_output=True,text=True,timeout=120)
        if sim.returncode or not (path/'wave.dat').is_file():
            raise RuntimeError(sim.stderr[-500:])
        wave=np.loadtxt(path/'wave.dat')
    return assess(wave,case,hashlib.sha256(deck.encode()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    args=p.parse_args()
    base.fetch(args.models)
    with ThreadPoolExecutor(args.workers) as pool:
        records=list(pool.map(partial(run,cache=args.models),cases()))
    taps.header.save(taps.HERE/'restart.csv',records)
    print(len(records),'clock restart runs completed')
