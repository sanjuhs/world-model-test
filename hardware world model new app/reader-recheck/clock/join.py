"""Join clock and data transistor decks. Use measured clock crossings, never the ideal sampling edge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass,asdict
import csv, hashlib, re, sys, subprocess, tempfile
from pathlib import Path
import numpy as np
import forward as f

sys.path.insert(0,str(f.HERE.parent/'analog'))
import link
from capture import capture
from functools import partial

@dataclass(frozen=True)
class Job:
    gbps: int=2
    pF: float=.8
    traffic: str='random'
    phase_ps: float=100
    cq_ps: int=50
    lanes: int=32
    step: int=4
    vio: float=.30
    nbytes: int=8
    mode: str='main'


def make(j):
    c=link.Case(series='joined',traffic='random' if j.traffic=='zero' else j.traffic,
                gbps=j.gbps,pF=j.pF,vio=j.vio,mux=True,cq_ps=j.cq_ps,step_ps=j.step,nbytes=j.nbytes)
    bits=link.payload(c)
    if j.traffic=='zero':
        bits=np.zeros_like(bits)
    s=link.deck(c,bits)
    clock=f.Clock(rate=c.gbps,c_pf=c.pF,vio=c.vio,lanes=j.lanes)
    orig=f.deck(clock)
    added=orig[orig.index('Vtx tx 0'):orig.index('.control')].replace('Xc','Xclk')
    # Reserve two lane loads for the explicitly simulated local inverters.
    added=added.replace(f'Cfan rec 0 {4*j.lanes}f',f'Cfan rec 0 {4*(j.lanes-2)}f')
    # Compensate the nominal propagation time using a preset at the transmitter.
    delay=276 if j.pF==.8 else 426
    launch=link.PRE+clock.ui*.5-delay+j.phase_ps
    added=added.replace('1990.0p',f'{launch-10:.8f}p')
    assert '1990.0p' not in added and 'Cfan rec 0 ' in added
    s,n=re.subn(r'(?m)^Vclk [^\n]*(?:\n\+[^\n]*)*',added+'Vclk rec clk 0',s,count=1)
    assert n==1
    s=s.replace('\nquit\n',' i(vtx) i(vwire) i(vamp) i(vbuf) v(rec)\nquit\n')
    if j.mode=='ss125':
        assert link.CORE==1.08 and j.pF==.8
        s=s.replace('tt_mos_pre','ss_mos_pre').replace('.temp 27','.temp 125')
        s=s.replace(' 1.2\n',' 1.08\n').replace('PULSE(0 1.2 ','PULSE(0 1.08 ')
        assert not re.search(r'(?<![0-9.])1\.2(?![0-9.])',s)
    return s,c,bits,launch-link.PRE


def run(j,cache):
    s,c,bits,launch=make(j)
    with tempfile.TemporaryDirectory(prefix='ddr-joined-',dir='/tmp') as d:
        work=Path(d)
        f.base.prepare(cache,work)
        (work/'link.sp').write_text(s)
        p=subprocess.run(['ngspice','-b','link.sp'],cwd=d,capture_output=True,text=True,timeout=420)
        if p.returncode or 'ngspice-47 done' not in p.stdout:
            raise RuntimeError(p.stdout[-1000:]+p.stderr[-1000:])
        wave=np.loadtxt(work/'wave.dat')
        assert wave.shape[1]==32 and np.isfinite(wave).all()
        warnings=' | '.join(sorted(set(re.findall(r'Warning:.*',p.stdout+p.stderr))))
    w=wave[:,:-5]
    t=w[:,0]*1e12
    start=link.PRE+link.WARM*1000/j.gbps
    stop=start+len(bits)*1000/j.gbps
    clkp=-wave[:,-5:-1]*[link.CORE,c.vio,link.CORE,link.CORE]
    clk=f.base.integrate(t,clkp,start,stop)*1000/(len(bits)*j.lanes)
    reference=j.phase_ps+(280 if j.mode=="ss125" else 0)
    r=link.analyze(c,bits,w,log=warnings,phase_ps=reference)
    q=capture(c,bits,w,phase_ps=reference)
    edges=f.edges(t,wave[:,-1]-link.CORE*.5)
    active=edges[(edges>=start)&(edges<stop)]
    er=max(abs(np.diff(active)/(1000/j.gbps)-1))
    ok=int(r['pass_screen'] and q['pair_errors']==0 and q['before_rise_ps'] is not None
           and len(active)==len(bits) and er<=.15)
    fields=('checked','transitions','errors','guard_errors','pad_margin_mV','q_margin_mV','valid_ps',
            'early_ps','late_ps','tx_core_fJ','tx_io_fJ','rx_core_fJ','rx_clk_fJ','vref_fJ',
            'mux_core_fJ','total_fJ','ideal_data_fJ','ideal_sel_fJ')
    result=dict(**asdict(j),launch_ps=launch,**{k:r[k] for k in fields},**q,
                **{f"forward_{rail}_fJ":value for rail,value in zip(f.RAILS,clk)},
                clock_fJ=sum(clk),clock_edges=len(active),width_distortion=er,pass_screen=ok,
                active_fJ=r['total_fJ']+sum(clk),warnings=warnings,
                sha256=hashlib.sha256(s.encode()).hexdigest())
    print(*(result[k] for k in ('gbps','pF','traffic','phase_ps','cq_ps','errors','pair_errors',
                                 'before_rise_ps','after_rise_ps','pad_margin_mV','pass_screen','active_fJ')),flush=True)
    return result


def jobs():
    for rate in (1,2,3):
        for cap in (.8,3.2):
            for pattern in ('quantized','random','zero'):
                yield Job(rate,cap,pattern)
    for cap in (.8,3.2):
        for phase in (-50,0,50,150,200,250):
            yield Job(2,cap,phase_ps=phase,mode='phase')
        yield Job(2,cap,step=2,mode='fine')
    for group in (16,64):
        for rate in (1,2,3):
            yield Job(rate,lanes=group,mode='share')


def save(name,rows):
    with (f.HERE/name).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,'.10g') if isinstance(v,float) else v for k,v in r.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    opt=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='hwm-joined-model-') as tmp:
        cache=opt.models or Path(tmp)
        f.base.fetch(cache)
        with ThreadPoolExecutor(opt.workers) as pool:
            save('joined.csv',list(pool.map(partial(run,cache=cache),jobs())))
