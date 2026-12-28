"""Quarter-rate 32-lane ICsprout55 ngspice replay. All four slices are explicit."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import hashlib
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'reader-prototype/analog'))
sys.dont_write_bytecode = True
import analog as base

CELLS = ROOT / 'reader-recheck/analog/cells.inc'
PRE = 2500
UI = 500
WARM = 8
RAILS = ('tx_mux', 'tx_core', 'tx_io', 'tx_clk', 'rx_core', 'rx_clk', 'refbias')
VIO = .30


@dataclass(frozen=True)
class Job:
    name: str = 'tt'
    corner: str = 'tt'
    lanes: int = 32
    pattern: str = 'random'
    nbytes: int = 1
    sample_ps: int = 425
    select_ps: int = 1000
    earliest_ps: int = 257
    latest_ps: int = 410
    joint_pF: float = .8
    esd_pF: float = .2
    ref_ohm: float = 50
    decouple_pF: float = 10
    offset_mV: int = 25
    jitter_ps: int = 20
    step_ps: int = 6
    output_fF: int = 10
    capture_ps: int = 400

    @property
    def core(self):
        return 1.2 if self.corner == 'tt' else 1.08

    @property
    def temp(self):
        return 27 if self.corner == 'tt' else 125


TT = Job()
SS = replace(TT, name='ss', corner='ss', sample_ps=575, earliest_ps=451, latest_ps=704)
SMOKE = replace(TT, name='smoke', lanes=2)


def cases():
    yield TT
    yield SS
    for c in (TT, SS):
        for name, kwargs in (
            ('early', dict(sample_ps=c.sample_ps-100)),
            ('late', dict(sample_ps=c.sample_ps+100)),
            ('quiet', dict(offset_mV=0, jitter_ps=0, esd_pF=0)),
            ('quantized', dict(pattern='quantized')),
            ('weak', dict(ref_ohm=250, decouple_pF=1)),
            ('heavy', dict(joint_pF=3.2)),
            ('aggressor', dict(pattern='aggressor')),
            ('offset_flip', dict(offset_mV=-25)),
            ('no_esd', dict(esd_pF=0)),
            ('no_offset', dict(offset_mV=0)),
            ('no_jitter', dict(jitter_ps=0)),
            ('strong', dict(ref_ohm=10, decouple_pF=40)),
        ):
            yield replace(c, name=c.name+'_'+name, **kwargs)
    yield replace(TT, name='tt_fine', step_ps=3)


def payload(c):
    if c.pattern == 'aggressor':
        return (np.arange(8*c.nbytes)[:,None] + np.arange(c.lanes)[None,:]) % 2
    with base.PAYLOADS.open() as f:
        rows = [row for row in csv.DictReader(f) if row['traffic']==c.pattern]
    words = [[int(rows[4*i+j//8][f'lane{j%8}']) for j in range(c.lanes)] for i in range(c.nbytes)]
    return np.unpackbits(np.array(words, dtype=np.uint8), axis=0, bitorder='little')


def pwl(name, seq, times, v, initial=0):
    pts = [f'V{name} {name} 0 PWL(0 {initial*v}']
    for level, t in zip(seq, times):
        if level != initial:
            pts.append(f'+ {t-10:.3f}p {initial*v} {t+10:.3f}p {level*v}')
            initial = level
    return '\n'.join(pts)+')'


def offsets(c):
    p, j = np.indices((4, c.lanes))
    return c.offset_mV * (1 - 2*((j+p) % 2)) / 1000.


def skew(c, idx):
    # Four deterministic aperture errors, repeated to preserve the cyclic window.
    return c.jitter_ps * np.array([-1., 1., 1., -1.])[idx%4]


def deck(c, bits):
    n = c.lanes
    seq = bits[np.arange(-WARM, len(bits)+8) % len(bits)]
    levels = np.arange(len(seq))
    edges = PRE + levels*UI
    end = edges[-1] + UI
    cells = CELLS.read_text().split('.subckt serialize')[0]
    lines = ['* Explicit four-phase array',
             f".lib '{base.LIB}' {c.corner}_mos_pre",
             f'.temp {c.temp}', '.options reltol=0.002 abstol=1p vntol=1u method=trap',
             cells, '.subckt hold a y en nb v', 'Xgate a x en nb v tg', 'X1 x z v inv',
             'X2 z y v inv', 'Xfeed y x nb en v tg', '.ends hold']
    for rail in RAILS:
        v = VIO if rail in ('tx_io','refbias') else c.core
        lines.append(f'V{rail} {rail} 0 {v}')
    # Divider output impedance = R. Decoupling includes 0.1 ohm series ESR.
    if c.ref_ohm:
        lines += [f'Rtop refbias ref {2*c.ref_ohm}', f'Rbot ref 0 {2*c.ref_ohm}',
                  'Resr ref dec .1', f'Cdec dec 0 {c.decouple_pF}p']
    else:
        lines += ['Videal ref 0 0.15']
    for p in range(4):
        state = (levels%4 == p).astype(int)
        lines += [pwl(f'ph{p}', state, edges, c.core),
                  pwl(f'ap{p}', 1-state, edges+c.sample_ps+skew(c,levels), c.core, 1),
                  f'Xta{p} ph{p} ta{p} tx_clk inv mult=4',
                  f'Xtb{p} ta{p} en{p} tx_clk inv mult=20',
                  f'Xtc{p} en{p} nb{p} tx_clk inv mult=24',
                  f'Ct{p} en{p} 0 25f', f'Ctb{p} nb{p} 0 25f',
                  f'Xra{p} ap{p} ra{p} rx_clk inv mult=6',
                  f'Xrb{p} ra{p} ck{p} rx_clk inv mult=32',
                  f'Cr{p} ck{p} 0 45f']
    heavy = c.joint_pF > 1
    drive = 'up=56 down=40 drive=11 rs=8' if heavy else 'up=18 down=12 drive=4 rs=12'
    r, l, pair = (.30, 2, .18) if heavy else (.25, .65, .04)
    offset = offsets(c)
    for j in range(n):
        for p in range(4):
            z = f'{p}_{j}'
            cq = c.earliest_ps + (c.latest_ps-c.earliest_ps)*((13*j+3*p)%n)/max(1,n-1)
            lines += [pwl('d'+z, seq[p::4,j], edges[::4]-c.select_ps+cq, c.core),
                      f'Xi{z} d{z} x{z} tx_mux inv',
                      f'Xj{z} x{z} b{z} tx_mux inv mult=2']
            if p >= 2:
                lines += [f'Xh{z} b{z} h{z} en0 nb0 tx_mux hold']
            inp = ('h' if p >= 2 else 'b') + z
            lines += [f'Xg{z} {inp} m{j} en{p} nb{p} tx_mux tg',
                      f'Vos{z} r{z} ref {offset[p,j]}',
                      f'Xs{z} pad{j} r{z} ck{p} q{z} rx_core sense',
                      f'Co{z} q{z} 0 {c.output_fF}f']
        lines += [f'Xa{j} m{j} a{j} tx_mux inv',
                  f'Xb{j} a{j} s{j} tx_mux inv mult=2',
                  f'Xtx{j} s{j} t{j} tx_core tx_io driver {drive}',
                  f'Rline{j} t{j} f{j} {r}', f'Lline{j} f{j} pad{j} {l}n',
                  f'Cpad{j} pad{j} 0 {c.joint_pF+c.esd_pF:.5f}p']
        if j:
            lines += [f'Cadj{j} pad{j-1} pad{j} {pair}p']
    obs = [f'i(v{r})' for r in RAILS]+['v(ref)']
    obs += [f'v(ck{p})' for p in range(4)] + [f'v(pad{j})' for j in range(n)]
    obs += [f'v(q{p}_{j})' for p in range(4) for j in range(n)]
    lines += ['.control','set wr_singlescale','set numdgt=10', 'save '+' '.join(obs),
              f'tran {c.step_ps}p {end}p 0 {c.step_ps}p',
              'wrdata wave.dat '+' '.join(obs), 'quit','.endc','.end']
    return '\n'.join(lines)+'\n'


def simulate(c, cache):
    b = payload(c)
    s = deck(c,b)
    with tempfile.TemporaryDirectory(prefix='hwm-array-') as t:
        path = Path(t)
        base.prepare(cache,path)
        (path/'array.sp').write_text(s)
        result = subprocess.run(['ngspice','-b','array.sp'], cwd=t, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=3600)
        text = result.stdout
        if result.returncode or not (path/'wave.dat').is_file() or 'aborted' in text.lower():
            raise RuntimeError(text[-2000:])
        w = np.loadtxt(path/'wave.dat')
    if w.shape[1] != 13+5*c.lanes or not np.all(np.isfinite(w)) or np.any(np.diff(w[:,0])<=0):
        raise ValueError('bad waveform')
    warnings = ' | '.join(sorted(set(re.findall(r'Warning:.*', text))))[:250]
    return b,w,warnings,hashlib.sha256(s.encode()).hexdigest()


def analyze(c, bits, w, warning, deck_hash):
    n, count = c.lanes, len(bits)
    t = w[:,0]*1e12
    start = PRE + WARM*UI
    end = start + count*UI
    mask = (t >= start) & (t < end)
    v = np.array([VIO if r in ('tx_io','refbias') else c.core for r in RAILS])
    # Integrate gross rail draw, W * ps -> pJ, divide by all transmitted bits.
    use = (t > start) & (t < end)
    if t[-1] < end + 3*UI:
        raise ValueError('truncated transient')
    tx = np.r_[start, t[use], end]
    trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    E = np.array([trap(np.r_[np.interp(start,t,y),y[use],np.interp(end,t,y)],tx)
                  for y in (-v*w[:,1:8]).T])*1000/bits.size
    nominal = start + UI*np.arange(count) + c.sample_ps + skew(c,np.arange(count))
    local = np.empty(count)
    for p in range(4):
        edges = base.rising(t,1-w[:,9+p]/c.core)
        index = np.searchsorted(edges, nominal[p::4]-10)
        if np.any(index >= len(edges)) or np.any(edges[index]-nominal[p::4] > UI):
            raise ValueError('missing clock evaluation edge')
        local[p::4] = edges[index]
    if not np.all(np.diff(local)>0):
        raise ValueError('crossed local phase ordering')
    taps = local[:,None] + np.arange(-25,26,5)[None,:]
    ref = np.interp(taps,t,w[:,8])
    pad = np.stack([np.interp(taps,t,x) for x in w[:,13:13+n].T],axis=-1)
    delta = (pad - ref[:,:,None] - offsets(c)[np.arange(count)%4,None,:])*(2*bits.astype(float)-1)[:,None,:]
    q = w[:,13+n:]
    sample = nominal[3::4] + c.capture_ps
    pos = np.arange(-UI,2*UI+1)
    checks = sample[:,None] + pos[None,:]
    observed = np.stack([np.interp(checks,t,y) for y in q.T],axis=-1)
    exp = bits.reshape(-1,4*n)
    logic = (observed/c.core-.5)*(2*exp.astype(float)-1)[:,None,:]
    errs = logic[:,UI,:] <= 0
    guard = logic[:,UI,:] < .25
    valid = np.all(logic >= .25,axis=(0,2))
    bad = pos[~valid]
    begin = after = None
    if valid[UI]:
        begin = int(-max(bad[bad<0])-1) if (bad<0).any() else UI
        after = int(min(bad[bad>0])-1) if (bad>0).any() else 2*UI
    # Separately check each held phase one UI after its own comparator trigger.
    first = np.zeros(bits.shape)
    for p in range(4):
        first[p::4] = np.stack([np.interp(local[p::4]+UI,t,x) for x in q[:,p*n:(p+1)*n].T], axis=-1)
    delayed_errors = int(((first >= c.core/2) != bits).sum())
    vr = w[mask,8]*1e3
    r = dict(**asdict(c), supply_V=c.core, temp_C=c.temp, checked=bits.size,
             errors=int(errs.sum()), guard_errors=int(guard.sum()), delayed_errors=delayed_errors,
             margin_mV=delta.min()*1e3, event_margin_mV=delta[:,5].min()*1e3,
             ref_min_mV=vr.min(), ref_max_mV=vr.max(), ref_pp_mV=np.ptp(vr),
             ref_edge_max_error_mV=abs(ref[:,5]-.15).max()*1000,
             local_min_ps=(local-nominal).min(), local_max_ps=(local-nominal).max(),
             setup_ps=begin, hold_ps=after, pass_screen=int(not guard.any() and
                  not delayed_errors and delta.min() >= .025),
             **{key+'_fJ': e for key,e in zip(RAILS,E)},
             total_fJ=E.sum(), active_mW=E.sum()*n*2/1000,
             samples=len(w), warnings=warning, sha256=deck_hash)
    return {k:float(f'{v:.9g}') if isinstance(v,float) else v for k,v in r.items()}


def run(c, cache, out):
    r = analyze(c, *simulate(c, cache))
    target = out/(c.name+'.csv')
    with target.open('w', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(r),lineterminator='\n')
        writer.writeheader()
        writer.writerow(r)
    print(*(r[k] for k in ('name','checked','errors','delayed_errors','margin_mV','ref_pp_mV',
                            'setup_ps','hold_ps','pass_screen','total_fJ')),flush=True)
    return r


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--workers',type=int,default=1)
    a.add_argument('--out',type=Path,default=Path('runs'))
    a.add_argument('--models',type=Path,default=Path('/tmp/hwm-analog'))
    a.add_argument('--case',default='all')
    a.add_argument('--index',type=int)
    a.add_argument('--list',action='store_true')
    a.add_argument('--shard',help='0/8 through 7/8')
    args=a.parse_args()
    jobs=list(cases())
    if args.list:
        for i,c in enumerate(jobs):
            print(i,c.name)
        return
    if args.index is not None:
        jobs=[jobs[args.index]]
    elif args.case=='smoke':
        jobs=[SMOKE]
    elif args.case!='all':
        jobs=[c for c in jobs if c.name in args.case.split(',')]
    if args.shard:
        i,total=map(int,args.shard.split('/'))
        if not 0<=i<total:
            raise ValueError('invalid shard')
        jobs=jobs[i::total]
    if not jobs:
        raise ValueError('empty selection')
    args.out.mkdir(parents=True,exist_ok=True)
    base.fetch(args.models)
    failures=[]
    with ThreadPoolExecutor(args.workers) as pool:
        futures={pool.submit(run,c,args.models,args.out):c for c in jobs}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                failures.append(futures[fut].name)
                print(futures[fut].name,repr(exc),flush=True)
    if failures:
        raise RuntimeError(f'failed jobs {failures}')


if __name__=='__main__':
    main()
