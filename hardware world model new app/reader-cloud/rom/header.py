"""Meter the header supply separately from the memory event source. No ROM layout is modeled."""
import argparse, csv, hashlib, itertools, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import partial
import numpy as np

HERE=Path(__file__).resolve().parent
PREV=HERE.parents[1]/'reader-prototype'
sys.path.insert(0,str(PREV/'analog'))
import analog as base


def cases():
    with (PREV/'rom/corners.csv').open() as f:
        corners=list(csv.DictReader(f))
    for temp,corner in zip((25,85),corners[:2]):
        assert corner['corner']==f'TT1P2V{temp}CCTYP'
        for width,cap,stack in itertools.product((16,64,256,512,640),(2,10,40),(1,2)):
            yield (temp,corner,width,cap,stack)


def deck(temp,corner,width,cap,stack):
    # Static divider is a local approximation to standby current at 1.2 V.
    # Near zero voltage its only purpose is to close the sleep leakage path.
    standby=float(corner['standby_uW'])
    load=1.2**2*1e6/standby
    # One read draws a 1 ns effective current pulse. Ramp endpoints each add half of 40 ps.
    pulse=float(corner['dynamic_pJ_read'])/1.2
    # Behavioral read source reduces draw at very low voltage and cannot drive VV negative.
    mos=f'Xhead vv gate vdd vdd pm1p2_svt_lp w=720n l=60n mr={width}'
    if stack==2:
        mos=(f'Xhead mid gate vdd vdd pm1p2_svt_lp w=720n l=60n mr={width}\n'
             f'Xseries vv gate mid vdd pm1p2_svt_lp w=720n l=60n mr={width}')
    return f"""* Supply gating proxy for one 16 KiB island
.lib '{base.LIB}' tt_mos_pre
.temp {temp}
.options reltol=0.0005 abstol=0.1p vntol=1u
Vs vdd 0 1.2
Vgate gate 0 PWL(0 1.2 2n 1.2 2.2n 0 42n 0 42.2n 1.2)
{mos}
Rleak vv 0 {load}
Cvirtual vv 0 {cap}p
Vread demand 0 PULSE(0 {pulse}m 32n 40p 40p 960p 100n)
Bread vv 0 I=V(demand)*min(1,max(0,V(vv)/0.6))
.control
set numdgt=11
set wr_singlescale
tran 10p 47n 0 10p
wrdata wave.dat v(vv) i(vs) i(vgate) v(demand)
quit
.endc
.end
"""


def run(item,cache):
    src=deck(*item)
    temp,r,width,cap,stack=item
    with tempfile.TemporaryDirectory(prefix='ic55-header-') as path:
        folder=Path(path)
        base.prepare(cache,folder)
        (folder/'gate.sp').write_text(src)
        log=subprocess.run(['ngspice','-b','gate.sp'],cwd=path,capture_output=True,text=True,timeout=100)
        if log.returncode or not (folder/'wave.dat').exists():
            raise RuntimeError(log.stderr[-1000:])
        w=np.loadtxt(folder/'wave.dat')
    t=w[:,0]*1e9
    v=w[:,1]
    p=-1.2*w[:,2]*1000
    assert max(t)>46.9 and min(t)<.1 and np.isfinite(w).all()
    trap=getattr(np,'trapezoid',None) or np.trapz
    def integral(y,a,b):
        xx=np.r_[a,t[(t>a)&(t<b)],b]
        return trap(np.interp(xx,t,y),xx)
    # mW ns = pJ. Power-on overhead is VDD rail through stabilization less steady draw.
    sleep=integral(p,.2,1.8)/1.6
    stand=integral(p,28,31)/3
    awake=integral(p,2,28)-26*stand
    sw=1.2*integral(-w[:,3]*1000,42,46)
    read=integral(p,32,40)-8*stand
    vmin=v[(t>=32)&(t<36)].min()
    reached=t[(t>2)&(v>=.95*1.2)]
    wake=reached[0]-2 if len(reached) else np.nan
    return dict(temp_C=temp,parallel=width,stack=stack,total_width_um=width*stack*.72,virtual_pF=cap,
        enabled_uW=float(r['enabled_uW']),standby_uW=float(r['standby_uW']),sleep_uW=sleep*1000,
        sleep_V=v[0],awake_standby_uW=stand*1000,wake95_ns=wake,
        wake_rail_pJ=awake,gate_charge_pJ=sw,total_wake_pJ=awake+sw,
        read_pJ=float(r['dynamic_pJ_read']),supply_read_pJ=read,
        wake_peak_mA=p[(t>=2)&(t<=28)].max()/1.2,
        read_min_V=vmin,pass_proxy=int(vmin>=1.14 and wake<=8 and v[0]<.6),
        warnings=' | '.join(sorted(set(line for line in (log.stdout+log.stderr).splitlines() if line.startswith('Warning:')))),
        sha256=hashlib.sha256(src.encode()).hexdigest())


def save(file,rows):
    with (HERE/file).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:format(v,'.10g') if isinstance(v,float) else v for k,v in row.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    a=parser.parse_args()
    base.fetch(a.models)
    with ThreadPoolExecutor(a.workers) as pool:
        table=list(pool.map(partial(run,cache=a.models),cases()))
    save('headers.csv',table)
    for x in table:
        if x['virtual_pF']==10:
            print(*[round(x[k],5) for k in ('temp_C','parallel','stack','sleep_uW','sleep_V','wake95_ns','total_wake_pJ','read_min_V','pass_proxy')])
