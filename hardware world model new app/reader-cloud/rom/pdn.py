"""Sixteen explicit gated islands sharing a supply loop. Synthetic parasitics and loads."""
import argparse,hashlib,itertools,subprocess,tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from header import base,save,cases
from pathlib import Path

def supply(item):
    dt,cap,decap,lin,k,parallel=item
    code=[f'* 16 header islands, {dt} ns spacing',
          f".lib '{base.LIB}' tt_mos_pre",'.temp 85','.options reltol=0.0005 abstol=0.1p vntol=1u method=gear',
          'Vs src 0 1.2','Rpath src n .05',f'Lpath n rail {lin}n',
          'Lcap rail np 20p','Rcap np dec .015',f'Ccap dec 0 {decap}n',
          'Cboard rail 0 20p']
    for i in range(16):
        t=2+dt*i
        code += [f'Vg{i} g{i} 0 PWL(0 1.2 {t}n 1.2 {t+.2}n 0)',
                 f'Xh{i} m{i} g{i} rail rail pm1p2_svt_lp w=720n l=60n mr={parallel}',
                 f'Xs{i} v{i} g{i} m{i} rail pm1p2_svt_lp w=720n l=60n mr={parallel}',
                 f'Cbank{i} v{i} 0 {cap}p']
        if k<0:
            code.append(f'Rload{i} v{i} 0 {1.44/9.016056e-6}')
        else:
            # One-point fit at VV=1.2V. Shape is an explicit sensitivity.
            code.append(f'Bload{i} v{i} 0 I=7.51338u*(1-exp(-max(0,V(v{i}))/0.03086))*exp({k}*(V(v{i})-1.2))')
    stop=2+dt*15+12
    obs=' '.join(f'v(v{i})' for i in range(16))
    code += ['.control','set wr_singlescale','set numdgt=10',f'tran 8p {stop}n 0 8p',
             'wrdata trace.dat i(vs) v(rail) '+obs,'quit','.endc','.end']
    return '\n'.join(code)+'\n'


def run(item,cache):
    dt,cap,decap,lin,k,par=item
    s=supply(item)
    with tempfile.TemporaryDirectory(prefix='hwm-inrush-') as folder:
        path=Path(folder)
        base.prepare(cache,path)
        (path/'supply.sp').write_text(s)
        proc=subprocess.run(['ngspice','-b','supply.sp'],cwd=folder,capture_output=True,text=True,timeout=180)
        if proc.returncode or 'aborted' in proc.stdout.lower() or not (path/'trace.dat').exists():
            raise RuntimeError(proc.stderr[-800:]+proc.stdout[-600:])
        a=np.loadtxt(path/'trace.dat')
    t=a[:,0]*1e9
    rail=a[:,2]
    banks=a[:,3:]
    assert len(t)>1000 and banks.shape[1]==16 and t[-1]>13.99+15*dt
    good=banks>=1.14
    start=np.arange(16)*dt+2
    # Final recovery time is used, not the first upcrossing.
    last_bad=np.array([max(t[~col]) for col in good.T])
    deadline=np.all(good | (t[:,None]<start+4))
    return dict(stagger_ns=dt,island_pF=cap,decap_nF=decap,loop_nH=lin,leakage_slope=k,
        parallel=par,sleep_uW_per_island=-a[0,1]*1.2e6/16,virtual_off_V=banks[0].mean(),
        rail_min_V=rail.min(),rail_max_V=rail.max(),droop_pct=100*(1-rail.min()/1.2),
        source_peak_mA=-a[:,1].min()*1e3,max_recovery_ns=max(last_bad-start)+.008,
        stable_by_4ns=int(deadline),pass_screen=int(rail.min()>=1.14 and rail.max()<=1.26 and deadline),
        sha256=hashlib.sha256(s.encode()).hexdigest())


def settings():
    return list(itertools.product((0,.25,1,4),(10,40),(2,10),(.15,.65),(-1,2), (512,)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    base.fetch(a.models)
    with ThreadPoolExecutor(a.workers) as pool:
        result=list(pool.map(partial(run,cache=a.models),settings()))
    save('power_delivery.csv',result)
    print('Passed',sum(r['pass_screen'] for r in result),'of',len(result))
    for r in result:
        if r['leakage_slope']==2 and r['loop_nH']==.65:
            print(*(round(r[k],4) for k in ('stagger_ns','island_pF','decap_nF','sleep_uW_per_island','droop_pct','rail_max_V','pass_screen')))
