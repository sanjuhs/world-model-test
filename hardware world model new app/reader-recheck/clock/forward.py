"""Differential forwarded-clock power and timing in ICsprout55. All rails metered."""
import csv
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
import tempfile
import subprocess
import sys
from functools import partial
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"reader-prototype"/"analog"))
import analog as base

N = 24   # count both clock edges, integer DDR cycles
WARM = 12
PRE = 2000.
RAILS = ("tx", "wire", "amp", "buf")

@dataclass(frozen=True)
class Clock:
    rate: float = 2
    c_pf: float = .8
    vio: float = .35
    lanes: int = 32
    width: int = 32
    tail: int = 2
    load_fF: float = 4
    corner: str = "tt"
    step: int = 3

    @property
    def vcore(self):
        return {"tt":1.2,"ss":1.08,"ff":1.32}[self.corner]

    @property
    def ui(self):
        return 1000/self.rate


def deck(p):
    u=p.ui
    core=p.vcore
    hot={"tt":27,"ss":85,"ff":0}[p.corner]
    lines=["* DDR forwarded clock, differential pair + PMOS input current mirror receiver",
           f".lib '{base.LIB}' {p.corner}_mos_pre", f".temp {hot}",
           ".options reltol=0.001 abstol=1p vntol=1u method=trap",
           ".subckt inv a y rail mult=1",
           "Xn y a 0 0 nm1p2_svt_lp w=360n l=60n mr=mult",
           "Xp y a rail rail pm1p2_svt_lp w=720n l=60n mr=mult",
           ".ends inv"]
    for rail in RAILS:
        lines.append(f"V{rail} {rail} 0 {p.vio if rail=='wire' else core}")
    lines += [f"Videal source 0 PULSE(0 {core} {PRE-10}p 20p 20p {u-20:.8f}p {2*u:.8f}p)",
              "Xc0 source s0 tx inv mult=1",
              "Xc1 s0 sp tx inv mult=3",
              "Xc2 sp sn tx inv mult=4"]
    # Complementary gates drive two single-ended nMOS output devices per leg.
    # Balanced final inverters. The initial complementary stage introduces skew.
    for x,other in (("p","n"),("n","p")):
        l,r,cc = (.65,.25,.04) if p.c_pf==.8 else (2,.30,.18)
        lines.extend([f"Xg{x} s{x} g{x} tx inv mult=12",
                      f"Xup{x} wire g{other} o{x} 0 nm1p2_svt_lp w=360n l=60n mr={p.width}",
                      f"Xdn{x} o{x} g{x} 0 0 nm1p2_svt_lp w=360n l=60n mr={p.width}",
                      f"Rs{x} o{x} e{x} {10+r}",
                      f"L{x} e{x} p{x} {l}n",
                      f"C{x} p{x} 0 {p.c_pf}p"])
    # PMOS pair senses near-ground signals. The tail is deliberately always
    # biased by a grounded gate. Static current, including between bits, counts.
    lines.extend([f"Cpair pp pn {cc}p",
          f"Xbias amp 0 tail amp pm1p2_svt_lp w=720n l=90n mr={p.tail}",
          "Xdp left pp tail amp pm1p2_svt_lp w=720n l=60n mr=12",
          "Xdn out pn tail amp pm1p2_svt_lp w=720n l=60n mr=12",
          "Xm1 left left 0 0 nm1p2_svt_lp w=360n l=60n mr=8",
          "Xm2 out left 0 0 nm1p2_svt_lp w=360n l=60n mr=8",
          "Xb1 out qb buf inv mult=1",
          "Xb2 qb qb2 buf inv mult=4",
          "Xb3 qb2 qb3 buf inv mult=12",
          f"Xb4 qb3 rec buf inv mult={max(12,p.lanes)}",
          f"Cfan rec 0 {p.lanes*p.load_fF}f",
          ".control","set wr_singlescale","set numdgt=10",
          f"tran {p.step}p {PRE+(N+WARM+5)*u:.9f}p 0 {p.step}p",
          "wrdata wave.dat i(vtx) i(vwire) i(vamp) i(vbuf) v(source) v(pp) v(pn) v(out) v(rec)",
          "quit",".endc",".end"])
    return "\n".join(lines)+"\n"


def edges(t,y):
    idx=np.where((y[1:]>=0)!=(y[:-1]>=0))[0]
    return t[idx]-y[idx]*(t[idx+1]-t[idx])/(y[idx+1]-y[idx])


def run(p,cache):
    source=deck(p)
    with tempfile.TemporaryDirectory(prefix='hwm-clk-',dir='/tmp') as tmp:
        root=Path(tmp)
        base.prepare(cache,root)
        (root/'pair.sp').write_text(source)
        log=subprocess.run(['ngspice','-b','pair.sp'],cwd=tmp,capture_output=True,text=True,timeout=120)
        if log.returncode or 'ngspice-47 done' not in log.stdout:
            raise RuntimeError(log.stdout[-500:]+log.stderr[-500:])
        wave=np.loadtxt(root/'wave.dat')
    warnings=" | ".join(sorted(set(row for row in (log.stdout+log.stderr).splitlines() if row.startswith("Warning:"))))
    assert wave.shape[1]==10 and np.isfinite(wave).all()
    t=wave[:,0]*1e12
    start=PRE+WARM*p.ui
    stop=start+N*p.ui
    power=-wave[:,1:5]*np.array([p.vcore,p.vio,p.vcore,p.vcore])
    mw=1000*base.integrate(t,power,start,stop)/(stop-start)
    static=1000*base.integrate(t,power,1200,1800)/600
    crossing=edges(t,wave[:,-1]-.5*p.vcore)
    ideal=edges(t,wave[:,5]-.5*p.vcore)
    initial=(t>=PRE-15)
    actual=edges(t[initial],wave[initial,-1]-.5*p.vcore)
    phase=None
    if len(actual)>=WARM+N:
        phase=np.mean(actual[WARM:WARM+N]-ideal[WARM:WARM+N])
    crossing=crossing[(crossing>=start)&(crossing<stop)]
    mask=(t>=start)&(t<stop)
    clock=wave[mask,-1]/p.vcore
    span=wave[mask,6]-wave[mask,7]
    # Require one edge per UI, no excessive alternating short/long cycles,
    # settled mid-levels on both phases. Measures distortion, not random jitter.
    min_eye,distortion=None,None
    if len(crossing)==N:
        distortion=max(abs(np.diff(crossing)-p.ui))
        sample=np.interp((crossing[1:]+crossing[:-1])/2,t,wave[:,-1])/p.vcore
        min_eye=min(abs(sample-.5))-.2
    ok=int(phase is not None and phase>0 and min_eye is not None and min_eye>0 and distortion<=.15*p.ui)
    return dict(**asdict(p),core_V=p.vcore,clock_MHz=p.rate*500,verified_edges=len(crossing),
                pass_screen=ok,average_lag_ps=phase,model_warning=warnings,UI_ps=p.ui,worst_width_error_ps=distortion,
                min_midpoint_guard_V=min_eye*p.vcore if min_eye is not None else None,
                differential_p2p_V=np.ptp(span),low_V=min(clock)*p.vcore,high_V=max(clock)*p.vcore,
                **{f"{r}_mW":m for r,m in zip(RAILS,mw)},total_mW=sum(mw),
                parked_mW=sum(static),array_W=sum(mw)*512/p.lanes/1000,
                fJ_raw_bit=sum(mw)*1000/p.lanes/p.rate if ok else None,
                hash=hashlib.sha256(source.encode()).hexdigest())


def cases():
    for lanes in (16,32,64):
        for rate in (1,2,3):
            for cap in (.8,3.2):
                for v in (.30,.35,.40):
                    yield Clock(rate,cap,v,lanes)


    for rate in (1,2,3):
        for cap in (.8,3.2):
            for corner in ("ss","ff"):
                yield Clock(rate,cap,.35,32,corner=corner)
            for load in (2,8):
                yield Clock(rate,cap,.35,32,load_fF=load)
            yield Clock(rate,cap,.35,32,step=1.5)
            yield Clock(rate,cap,.35,32,tail=4)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--smoke",action="store_true")
    opt=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='hwm-clk-model-') as tmp:
        cache=opt.models or Path(tmp)
        base.fetch(cache)
        grid=list(cases()) if not opt.smoke else [Clock(rate=r,c_pf=c,tail=i) for r in (1,2,3) for i in (2,4,8) for c in (.8,3.2)]
        with ThreadPoolExecutor(opt.workers) as pool:
            rows=list(pool.map(partial(run,cache=cache),grid))
    if not opt.smoke:
        with (HERE/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k:format(v,'.11g') if isinstance(v,float) else v for k,v in r.items()})
    for r in rows:
        if r['lanes']==32 and r["vio"]==.35:
            print(*[str(r[k])[:7] for k in ('rate','c_pf','tail','total_mW','amp_mW','parked_mW','pass_screen','verified_edges','worst_width_error_ps','min_midpoint_guard_V','array_W')])


if __name__=="__main__":
    main()
