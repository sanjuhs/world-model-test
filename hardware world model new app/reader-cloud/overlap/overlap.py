"""Simulate overlapping reads and staggered precharge of the next ROM banks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, asdict, replace
from functools import partial
import hashlib
import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"rom"))
import header

base = header.base
CORNER = next(x[1] for x in header.cases() if x[0] == 85)
READ = float(CORNER['dynamic_pJ_read'])
IDLE = float(CORNER['standby_uW'])
ON = float(CORNER['enabled_uW'])
START, WAKE, SWAP, END, STOP = 4, 12, 32, 44, 48
FLOOR, CEILING = 1.14, 1.26


@dataclass(frozen=True)
class Case:
    name: str = 'base'
    parallel: int = 512
    stagger_ns: float = 4
    phase_ns: float = 0
    bank_pF: float = 10
    R_mohm: float = 50
    L_nH: float = .65
    C_nF: float = 2
    ESL_pH: float = 20
    ESR_mohm: float = 15
    read_factor: float = 1
    pulse_ns: float = 1
    step_ps: int = 8
    groups: int = 1
    group_delay_ns: float = 0
    pre_ns: int = 0
    VDD: float = 1.2


def schedule(c):
    """IDs 0..3 hold the current weights and 4..7 their replacements in each group."""
    assert c.pre_ns%4 == 0 and c.pulse_ns+.04<2
    for i in range(8*c.groups):
        group, bank = divmod(i,8)
        new = bank >= 4
        wake = WAKE+c.pre_ns+c.phase_ns+(bank-4)*c.stagger_ns+group*c.group_delay_ns
        begin = SWAP+c.pre_ns if new else START
        finish = (END if new else SWAP)+c.pre_ns
        if c.name == 'no_wake':
            begin,finish = ((END,END) if new else (START,END+c.pre_ns))
        if new:
            assert wake+4<=SWAP+c.pre_ns
        yield i,new,wake,range(begin+(bank%4)//2*2,finish,4)


def source(c):
    lines = ['* four hot + four cold macros per 64 Gbit/s body stream',
        f".lib '{base.LIB}' tt_mos_pre", '.temp 85',
        '.options reltol=0.0005 abstol=0.1p vntol=1u method=gear',
        f'Vs src 0 {c.VDD}',f'Rpath src n {c.R_mohm}m',f'Lpath n rail {c.L_nH}n',
        f'Lcap rail np {c.ESL_pH}p',f'Rcap np dec {c.ESR_mohm}m',
        f'Ccap dec 0 {c.C_nF}n','Cboard rail 0 20p']
    amp = READ*c.read_factor/(1.2*c.pulse_ns)
    sw = SWAP+c.pre_ns
    for i,new,wake,times in schedule(c):
        gate = '0'
        if new:
            gate = f'PWL(0 {c.VDD} {wake}n {c.VDD} {wake+.2}n 0)'
            if c.name == 'no_wake':
                gate = str(c.VDD)
        pulse = ['0 0']
        for t in times:
            pulse.extend([f'{t}n 0', f'{t+.04}n {amp}m',
                          f'{t+c.pulse_ns}n {amp}m', f'{t+c.pulse_ns+.04}n 0'])
        # Change enabled vs. standby bias over 40 ps around handoff.
        if not new:
            static = f'{ON}u' if c.name == 'no_wake' else f'PWL(0 {ON}u {sw}n {ON}u {sw+.04}n {IDLE}u)'
        else:
            static = f'{IDLE}u' if c.name == 'no_wake' else f'PWL(0 {IDLE}u {sw-.04}n {IDLE}u {sw}n {ON}u)'
        drive = 'PWL('+' '.join(pulse)+')' if len(pulse)>1 else '0'
        lines += [f'Vh{i} g{i} 0 {gate}',
            f'Xh{i} m{i} g{i} rail rail pm1p2_svt_lp w=720n l=60n mr={c.parallel}',
            f'Xs{i} v{i} g{i} m{i} rail pm1p2_svt_lp w=720n l=60n mr={c.parallel}',
            f'Cbank{i} v{i} 0 {c.bank_pF}p',f'Vstatic{i} u{i} 0 {static}',
            f'Bstatic{i} v{i} 0 I=V(u{i})/1.2*(1-exp(-max(0,V(v{i}))/0.03086))*exp(2*(V(v{i})-1.2))',
            f'Vread{i} d{i} 0 {drive}',
            f'Bread{i} v{i} 0 I=V(d{i})*min(1,max(0,V(v{i})/0.6))']
    fields=' '.join(f'v({tag}{i})' for tag in ('v','d') for i in range(8*c.groups))
    lines += ['.control','set wr_singlescale','set numdgt=11',
              f'tran {c.step_ps}p {STOP+c.pre_ns}n 0 {c.step_ps}p',
              'wrdata wave.dat i(vs) v(rail) '+fields,'quit','.endc','.end']
    return '\n'.join(lines)+'\n'


def measure(c, a):
    n=8*c.groups
    assert a.shape[1]==3+2*n and np.isfinite(a).all()
    t=a[:,0]*1e9
    assert t[0] < 1e-5 and t[-1] >= STOP+c.pre_ns-1e-5 and np.all(np.diff(t)>0)
    assert np.max(np.diff(t))*1000 <= c.step_ps+.001
    vs=-a[:,1]*1000
    rail=a[:,2]
    v=a[:,3:3+n]
    d=a[:,3+n:]*1000
    awake=np.zeros_like(v,dtype=bool)
    for i,new,wake,_ in schedule(c):
        if not new:
            awake[:,i]=True
        elif c.name!='no_wake':
            awake[:,i]=t>=wake+4
    assert np.all(awake[d>0])
    # Every reference read should integrate to the intended nominal charge.
    trap=getattr(np,"trapezoid",None) or np.trapz
    nominal=float(trap(d.sum(axis=1),t)*1.2)
    count=(END+c.pre_ns-START)*c.groups
    assert abs(nominal-count*READ*c.read_factor)<.001
    read_power=(v*d*np.clip(v/.6,0,1)).sum(axis=1)
    idx=np.unravel_index(np.argmin(np.where(d>0,v,99)), v.shape)
    ready=v[awake]
    margin=min(rail.min()-FLOOR, CEILING-rail.max(),ready.min()-FLOOR,CEILING-ready.max())
    overlap=(t[:,None]>=WAKE+c.pre_ns)&(t[:,None]<SWAP+c.pre_ns)
    post=t[:,None]>=SWAP+c.pre_ns
    return dict(**asdict(c), reads=count,read_min_V=v[idx],worst_bank=idx[1],worst_ns=t[idx[0]],
        overlap_min_V=v[(d>0)&overlap].min(),after_swap_min_V=v[(d>0)&post].min(),
        ready_min_V=ready.min(), ready_max_V=ready.max(),rail_min_V=rail.min(),rail_max_V=rail.max(),
        peak_source_mA=vs.max(),nominal_read_pJ=nominal/count,
        load_pJ_per_read=trap(read_power,t)/count,source_pJ=trap(c.VDD*vs,t),
        worst_margin_mV=1000*margin,pass_screen=int(margin>=0))


def simulate(c,cache):
    code = source(c)
    with tempfile.TemporaryDirectory(prefix='overlap-') as folder:
        work=Path(folder)
        base.prepare(cache,work)
        (work/'bank.sp').write_text(code)
        p=subprocess.run(['ngspice','-b','bank.sp'],cwd=work,capture_output=True,text=True,timeout=240)
        log=p.stdout+'\n'+p.stderr
        if p.returncode or 'aborted' in log.lower() or not any(f'ngspice-{v} done' in log for v in (42,47)):
            raise RuntimeError(log[-2000:])
        a=np.loadtxt(work/'wave.dat')
    r=measure(c,a)
    r.update(warnings=' | '.join(sorted(set(s for s in log.splitlines() if s.startswith('Warning:')))),
             sha256=hashlib.sha256(code.encode()).hexdigest())
    print(c.name,c.parallel,c.groups,round(r['worst_margin_mV'],3),r['pass_screen'],flush=True)
    if c.name=='base' or c.name=='light':
        t=a[:,0]*1e9
        # Preserve native samples around the first wake for a compact audit trace.
        keep=np.flatnonzero((t>=11.8)&(t<=13.4))
        return r, [dict(case=c.name,parallel=c.parallel,time_ns=t[j],rail_V=a[j,2],
                       reading_V=a[j,3],waking_V=a[j,7],source_mA=-1000*a[j,1]) for j in keep]
    return r,[]


def settings():
    for width in (512,640):
        c=Case(parallel=width)
        strong=replace(c,name='light',R_mohm=20,L_nH=.15,C_nF=10,ESL_pH=5,ESR_mohm=8)
        yield replace(c,name='no_wake')
        yield replace(c,name='together',stagger_ns=0)
        yield c
        yield strong
        for offset in (.25,.5,.75,1,1.25,1.5,1.75):
            yield replace(c,name='phase',phase_ns=offset)
        for k,v in [('R_mohm',20),('L_nH',.15),('C_nF',10),('ESL_pH',5),('ESR_mohm',8)]:
            yield replace(c,name='change_'+k,**{k:v})
        for pdn in (c,strong):
            for k,v in [('step_ps',4),('pre_ns',40),('read_factor',1.2),('pulse_ns',.75),
                        ('pulse_ns',1.25),('bank_pF',40),('VDD',1.188)]:
                yield replace(pdn,name='vary_'+k,**{k:v})
        if width==640:
            for pdn,groups in itertools.product((c,strong),(2,4)):
                for delay in (0,1):
                    yield replace(pdn,name='shared',groups=groups,group_delay_ns=delay)
            for pdn in (c,strong):
                yield replace(pdn,name='combined',phase_ns=1,pre_ns=40,VDD=1.188,read_factor=1.2)
                yield replace(pdn,name='combined_wide',parallel=896,phase_ns=1,pre_ns=40,
                              VDD=1.188,read_factor=1.2)


def save(path,rows):
    with (HERE/path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,'.11g') if isinstance(v,float) else v for k,v in r.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    base.fetch(args.models)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows, traces=zip(*pool.map(partial(simulate,cache=args.models),settings()))
    save('results.csv',rows)
    save('trace.csv',list(itertools.chain.from_iterable(traces)))
