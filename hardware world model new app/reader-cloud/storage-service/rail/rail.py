"""Single-region six-bank ROM handoff proxy, using the overlap/ current model."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
import numpy as np

SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC.parent))
sys.path.insert(0,str(SRC.parents[1]/'overlap'))
import schedule as rom
from overlap import READ,IDLE,ON,FLOOR,CEILING,base

# Four adjacent groups in the 56-group case. The other 52 groups are external.
REGION=4
BASE_GROUP=52
BANKS=12*REGION
SWAP=352
END=SWAP+24
FIRST=4
POLICY={'serial','local4','sync','quiet'}


@dataclass(frozen=True)
class Run:
    policy:str='local4'
    network:str='low'
    pulse_ns:float=1
    charge:float=1.2
    voltage:float=1.188
    step_ps:int=8
    packing:str='dense'
    parallel:int=896
    region:int=BASE_GROUP
    phase_ns:float=0
    period:int=138

    def wake(self,j):
        g,b=divmod(j,12)
        assert b>=6
        if self.policy=='serial':
            return SWAP-(6*56+8)+(b-6)*56+self.region+g+self.phase_ns
        if self.policy=='local4':
            return SWAP-32+(b-6)*4+g+self.phase_ns
        if self.policy=='sync':
            return SWAP-8+self.phase_ns
        return None

    def window(self):
        if self.packing=='aligned' and self.policy!='serial':
            return SWAP-88
        return 0


def calendar(c):
    """Preceding and following sets. First return is after the plotted read clock."""
    assert c.policy in POLICY and c.region in (0,52)
    result=[[] for _ in range(BANKS)]
    first=6144
    center=rom.request(first,c.period,c.packing,3)[0]
    for n in range(first-200,first+13):
        slot,stripe,pair,row=rom.request(n,c.period,c.packing,3)
        time=SWAP+2*(slot-center)
        if time<FIRST+c.window() or time>=END:
            continue
        if c.policy=='quiet':
            stripe=0
        for i in range(REGION):
            for k in [0,1]:
                j=i*12+stripe*6+pair*2+k
                result[j].append(time)
    assert all(min(np.diff(t))>=6 for t in result if len(t)>1)
    return result


def network(name):
    # mOhm, nH, nF, pH, mOhm
    return dict(standard=(50,.65,2,20,15),low=(20,.15,10,5,8),cap=(50,.65,10,20,15),
                extra=(20,.15,20,5,8))[name]


def deck(c):
    start=c.window()
    sw=SWAP-start
    r,l,cap,esl,esr=network(c.network)
    lines=['* 4 groups x 6 on + 6 replacement banks, 2 ns slots',
        f".lib '{base.LIB}' tt_mos_pre", '.temp 85',
        '.options reltol=0.0005 abstol=0.1p vntol=1u method=gear',
        f'Vs src 0 {c.voltage}',f'Rpath src n {r}m',f'Lpath n rail {l}n',
        f'Lcap rail np {esl}p',f'Rcap np dec {esr}m',f'Ccap dec 0 {cap}n','Cboard rail 0 20p']
    amp=READ*c.charge/(1.2*c.pulse_ns)
    for i,times in enumerate(calendar(c)):
        new=i%12>=6
        gate='0'
        if new:
            if c.policy=='quiet':
                gate=str(c.voltage)
            else:
                wake=c.wake(i)-start
                assert 0<wake<=sw-4
                gate=f'PWL(0 {c.voltage} {wake}n {c.voltage} {wake+.2}n 0)'
        else:
            if c.policy!='quiet':
                gate=f'PWL(0 0 {sw+6}n 0 {sw+6.2}n {c.voltage})'
        pulse=['0 0']
        for tm in times:
            t=tm-start
            pulse.extend([f'{t}n 0',f'{t+.04}n {amp}m',f'{t+c.pulse_ns}n {amp}m',f'{t+c.pulse_ns+.04}n 0'])
        if c.policy=='quiet':
            static=f'{IDLE if new else ON}u'
        elif new:
            static=f'PWL(0 {IDLE}u {sw-.04}n {IDLE}u {sw}n {ON}u)'
        else:
            static=f'PWL(0 {ON}u {sw}n {ON}u {sw+.04}n {IDLE}u)'
        drive='PWL('+' '.join(pulse)+')' if times else '0'
        lines += [f'Vh{i} g{i} 0 {gate}',
            f'Xh{i} m{i} g{i} rail rail pm1p2_svt_lp w=720n l=60n mr={c.parallel}',
            f'Xs{i} v{i} g{i} m{i} rail pm1p2_svt_lp w=720n l=60n mr={c.parallel}',
            f'Cbank{i} v{i} 0 10p',f'Vstatic{i} u{i} 0 {static}',
            f'Bstatic{i} v{i} 0 I=V(u{i})/1.2*(1-exp(-max(0,V(v{i}))/0.03086))*exp(2*(V(v{i})-1.2))',
            f'Vread{i} d{i} 0 {drive}',
            f'Bread{i} v{i} 0 I=V(d{i})*min(1,max(0,V(v{i})/0.6))']
    fields=' '.join(f'v({tag}{i})' for tag in ('v','d') for i in range(BANKS))
    lines+=['.control','set wr_singlescale','set numdgt=11',
            f'tran {c.step_ps}p {END-start}n 0 {c.step_ps}p',
            'wrdata wave.dat i(vs) v(rail) '+fields,'quit','.endc','.end']
    return '\n'.join(lines)+'\n'


def run(c,cache):
    code=deck(c)
    with tempfile.TemporaryDirectory(prefix='sixrail-') as d:
        work=Path(d)
        base.prepare(cache,work)
        (work/'banks.sp').write_text(code)
        proc=subprocess.run(['ngspice','-b','banks.sp'],cwd=d,capture_output=True,text=True,timeout=480)
        log=proc.stdout+'\n'+proc.stderr
        if proc.returncode or 'aborted' in log.lower() or not any(f'ngspice-{v} done' in log for v in (42,47)):
            raise RuntimeError(log[-1500:])
        a=np.loadtxt(work/'wave.dat')
    r,trace=measure(c,a)
    r.update(warnings=' | '.join(sorted(set(x for x in log.splitlines() if x.startswith('Warning:')))),
             sha256=hashlib.sha256(code.encode()).hexdigest())
    return r,trace


def measure(c,a):
    trap=getattr(np,'trapezoid',None) or np.trapz
    t=a[:,0]*1e9+c.window()-SWAP
    assert t[-1]>=END-SWAP-1e-5 and np.min(np.diff(t))>0
    assert np.max(np.diff(t))*1000<=c.step_ps+.001
    assert a.shape[1]==3+2*BANKS and np.isfinite(a).all()
    supply=-a[:,1]*1000
    rail=a[:,2]
    v=a[:,3:3+BANKS]
    d=a[:,3+BANKS:]*1000
    active=np.zeros_like(v,dtype=bool)
    requests=calendar(c)
    n=0
    for i,times in enumerate(requests):
        if i%12<6:
            active[:,i]=True if c.policy=='quiet' else t<6
        elif c.policy!='quiet':
            active[:,i]=t>=c.wake(i)-SWAP+4
        # mA ns are pC, one pC times 1.2 V is 1.2 pJ nominal read charge.
        assert abs(trap(d[:,i],t)*1.2-len(times)*READ*c.charge)<.0005
        n+=len(times)
    reading=d>0
    assert active[reading].all()
    energy=trap((d*v*np.clip(v/.6,0,1)).sum(axis=1),t)
    ready_min=np.where(active,v,np.inf).min(axis=1)
    ready_max=np.where(active,v,-np.inf).max(axis=1)
    read_min=np.where(reading,v,np.inf).min(axis=1)
    j=read_min.argmin()
    worst=np.minimum(np.minimum(ready_min,rail)-FLOOR,CEILING-np.maximum(ready_max,rail))
    wi=worst.argmin()
    start=(-(6*56+8)+c.region if c.policy=='serial' else -32)+c.phase_ns
    if c.policy=='sync':
        start=-8
    lo=(t>=start)&(t<0)
    post=t>=0
    pre=t<start
    r=dict(**asdict(c),reads=n,duration_ns=END-c.window(),first_wake_ns=start if c.policy!='quiet' else '',
           rail_min_V=rail.min(),rail_max_V=rail.max(),ready_min_V=ready_min.min(),ready_max_V=ready_max.max(),
           read_min_V=read_min[j],worst_read_ns=t[j],worst_ready_ns=t[wi],pre_min_V=read_min[pre].min(),
           overlap_min_V=read_min[lo].min(),after_swap_min_V=read_min[post].min(),
           peak_source_mA=supply.max(),supply_pJ=trap(supply*c.voltage,t),read_pJ=energy/n,
           nominal_pJ=READ*c.charge,margin_mV=1000*worst[wi],pass_screen=int(worst[wi]>=0))
    trace=[]
    for k in np.flatnonzero(abs(t-t[wi])<.095):
        trace.append(dict(time_ns=t[k],rail_V=rail[k],ready_min_V=ready_min[k],ready_max_V=ready_max[k],
                     read_min_V=read_min[k] if np.isfinite(read_min[k]) else '',source_mA=supply[k]))
    return r,trace
