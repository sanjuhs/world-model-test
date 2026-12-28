"""Two adjacent split-rail DDR data lanes. No inter-chip clock path in this deck."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'reader-prototype/analog'))
sys.dont_write_bytecode = True
import analog as base  # noqa: E402

CORE = 1.2
PRE = 2000
WARM = 12
CACHE = Path('/tmp/hwm-analog')
RAILS = ('tx_core', 'tx_io', 'rx_core', 'rx_clk', 'vref')


@dataclass(frozen=True)
class Case:
    series: str = 'grid'
    traffic: str = 'random'
    gbps: float = 2
    pF: float = .8
    vio: float = .30
    skew_ps: int = 0
    nbytes: int = 8
    lane: int = 0
    byte_index: int = 0
    ref_offset_mV: int = 0
    load_fF: int = 10
    step_ps: float = 4
    corner: str = 'tt'
    temp_C: int = 27
    mux: bool = False
    cq_ps: int = 50


def payload(c):
    # Per-lane bytes, LSB first. Remove original per-byte 01 markers.
    b = base.stream(c.traffic, c.byte_index + c.nbytes).reshape(-1, 10, 8)
    a = b[c.byte_index:, 2:, c.lane:c.lane+2].reshape(-1, 2)
    assert a.shape == (8*c.nbytes, 2) and len(a) >= WARM
    return a


def pwl(name, seq, t0, ui):
    last = 0
    pts = [f'V{name} {name} 0 PWL(0 0']
    for k, bit in enumerate(seq):
        if bit != last:
            t = t0 + k * ui
            pts.append(f'+ {t-10:.6f}p {last*CORE} {t+10:.6f}p {bit*CORE}')
            last = bit
    return '\n'.join(pts) + ')'


def channels(c):
    if c.pF == .8:
        return dict(R_ohm=.25, L_nH=.65, mutual_pF=.04, up=18, down=12, drive=4, rs=12)
    if c.pF == 3.2:
        return dict(R_ohm=.30, L_nH=2, mutual_pF=.18, up=56, down=40, drive=11, rs=8)
    raise ValueError('undefined load')


def rails(c):
    return np.array([CORE, c.vio, CORE, CORE, c.vio / 2 + c.ref_offset_mV / 1000])


def deck(c, bits):
    ui = 1000 / c.gbps
    e = np.concatenate((bits[-WARM:], bits, bits[:5]))
    stop = PRE + (len(e) - .25) * ui
    h = channels(c)
    lines = ['* Split supply DDR, two adjacent wires',
             f".lib '{base.LIB}' {c.corner}_mos_pre",
             f'.temp {c.temp_C}', '.options reltol=0.001 abstol=1p vntol=1u method=trap',
             (HERE / 'cells.inc').read_text()]
    lines += [f'V{r} {r} 0 {v}' for r, v in zip(RAILS, rails(c))]
    lines += [pwl('clk', 1 - np.arange(len(e)) % 2, PRE + .5*ui, ui),
              'Xc0 clk nck rx_clk inv mult=2', 'Xc1 nck co rx_clk inv mult=5',
              'Xc2 co ce rx_clk inv mult=5', 'Cce ce 0 3f', 'Cco co 0 3f',
              f'Cc p0 p1 {h["mutual_pF"]}p']
    if c.mux:
        lines += ['Vmux_core mux_core 0 1.2',
                  pwl('sel', 1 - np.arange(len(e)) % 2, PRE + c.skew_ps, ui),
                  'Xselb sel sb mux_core inv mult=3', 'Xselt sb st mux_core inv mult=3']
    for j in range(2):
        if c.mux:
            for tag, off in [('i', 0), ('j', 1)]:
                lines.append(pwl(f'{tag}{j}', e[off::2, j], PRE + c.skew_ps + c.cq_ps, 2*ui))
            lines += [f'Xmx{j} i{j} j{j} st sb serial{j} mux_core serialize']
            pin = 'serial'
        else:
            lines.append(pwl(f'i{j}', e[:, j], PRE + c.skew_ps, ui))
            pin = 'i'
        lines += [f'Xtx{j} {pin}{j} a{j} tx_core tx_io driver up={h["up"]} down={h["down"]} drive={h["drive"]} rs={h["rs"]}',
                  f'Rline{j} a{j} b{j} {h["R_ohm"]}',
                  f'Lline{j} b{j} p{j} {h["L_nH"]}n',
                  f'Cg{j} p{j} 0 {c.pF}p']
        for phase in 'eo':
            lines += [f'Xsa{phase}{j} p{j} vref c{phase} q{phase}{j} rx_core sense',
                      f'Cl{phase}{j} q{phase}{j} 0 {c.load_fF}f']
    observe = [f'i(v{r})' for r in RAILS]
    observe += [f'v({n})' for n in ['ce', 'co', 'p0', 'p1', 'qe0', 'qe1', 'qo0', 'qo1']]
    observe += [f'{what}({name})' for r in ['i0', 'i1', 'clk']
                for what, name in [('v', r), ('i', 'v' + r)]]
    if c.mux:
        observe += ['i(vmux_core)', 'v(j0)', 'i(vj0)', 'v(j1)', 'i(vj1)', 'v(sel)', 'i(vsel)']
    lines += ['.control', 'set wr_singlescale', 'set numdgt=12',
              f'tran {c.step_ps}p {stop:.6f}p 0 {c.step_ps}p',
              'wrdata wave.dat ' + ' '.join(observe), 'quit', '.endc', '.end']
    return '\n'.join(lines) + '\n'


def simulate(c):
    bits = payload(c)
    with tempfile.TemporaryDirectory(prefix='ddr-check-', dir='/tmp') as d:
        work = Path(d)
        base.prepare(CACHE, work)
        (work / 'link.sp').write_text(deck(c, bits))
        p = subprocess.run(['ngspice', '-b', 'link.sp'], cwd=work, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=300)
        if p.returncode or not (work / 'wave.dat').is_file() or 'ngspice-47 done' not in p.stdout:
            raise RuntimeError(p.stdout[-2400:])
        w = np.loadtxt(work / 'wave.dat')
        if w.shape[1] != (27 if c.mux else 20) or not np.isfinite(w).all() or np.any(np.diff(w[:, 0]) <= 0):
            raise ValueError('invalid transient')
        warnings = sorted(set(re.findall(r'Warning:.*', p.stdout)))
    return bits, w, ' | '.join(warnings)


def cases():
    for gbps in (2, 3, 1):
        for v in (.30, .40):
            for pF in (.8, 3.2):
                for traffic in ('random', 'quantized'):
                    yield Case('grid', traffic, gbps, pF, v)
    for skew in (-50, 50, -150, 150, -250, 250):
        for pF in (.8, 3.2):
            yield Case('skew', 'random', 2, pF, .30, skew)


def analyze(c, bits, w, log='', phase_ps=0):
    """Integrate an integer number of cyclic periods; check every held DDR decision."""
    ui = 1000 / c.gbps
    n = len(bits)
    t = w[:, 0] * 1e12
    start = PRE + WARM*ui
    end = start + n*ui
    # Rail W x ps yields pJ. Include returned charge. PWL sources reported separately.
    power = -w[:, 1:6] * rails(c)
    load = -w[:, [14, 16, 18]] * w[:, [15, 17, 19]]
    mux = getattr(c, 'mux', False)
    if mux:
        power = np.c_[power, -CORE * w[:, 20]]
        extra = -w[:, [21, 23, 25]] * w[:, [22, 24, 26]]
        load[:, :2] += extra[:, :2]
        load = np.c_[load, extra[:, 2]]
    energy = base.integrate(t, power, start, end) * 1e3 / bits.size
    pwin = base.integrate(t, load, start, end) * 1e3 / bits.size
    local = np.empty(n)
    nominal = start + (np.arange(n) + .5) * ui + phase_ps
    for k in range(2):
        sample = nominal[k::2]
        falls = base.rising(t, 1 - w[:, 6+k] / CORE)
        i0 = np.searchsorted(falls, sample - .5*ui)
        i1 = np.searchsorted(falls, sample + .5*ui)
        if not np.all(i1 - i0 == 1):
            raise ValueError('missing/extra local clock edge or phase outside check window')
        local[k::2] = falls[i0]
    signed = 2*bits.astype(float) - 1

    def interpolate(taps, lanes):
        return np.stack([np.interp(taps, t, s) for s in w[:, lanes].T], axis=-1)

    def decision(offset):
        taps = local[:, None] + np.array(offset)[None, :] * ui
        q = np.empty((n, len(offset), 2))
        for k in range(2):
            q[k::2] = interpolate(taps[k::2], slice(10 + 2*k, 12 + 2*k))
        return (q - CORE/2) * signed[:, None, :]

    pad = interpolate(local[:, None] + np.linspace(-.05,.05,11)[None, :]*ui, slice(8, 10))
    pad_delta = (pad - rails(c)[-1]) * signed[:, None, :]
    q_delta = decision(np.linspace(.75, 1.75, 101))
    errors = int((q_delta[:, 25, :] <= 0).sum())
    guard = int((q_delta.min(axis=1) < .30).sum())
    pad_margin = pad_delta.min() * 1000
    valid = np.all(decision(np.linspace(0, 1.75, 176)) >= .30, axis=(0, 2))
    late = np.where(~valid)[0]
    t_valid = ((late.max() + 1) if len(late) else 0)*.01*ui if valid[-1] else None
    ok = int(errors == 0 and guard == 0 and pad_margin >= 25)
    within = (t >= start) & (t < end)
    r = dict(**asdict(c), **channels(c), checked=bits.size, errors=errors, guard_errors=guard,
             pass_screen=ok, verified_bits=bits.size if not errors else 0,
             transitions=int((np.roll(bits, 1, axis=0) != bits).sum()),
             pad_margin_mV=pad_margin, edge_pad_margin_mV=pad_delta[:, 5].min()*1e3,
             pad_min_mV=w[within, 8:10].min()*1e3, pad_max_mV=w[within, 8:10].max()*1e3,
             q_margin_mV=(q_delta.min() - .30)*1e3, valid_ps=t_valid,
             early_ps=(local - nominal).min(), late_ps=(local - nominal).max(),
             **{rail + '_fJ': e for rail, e in zip(RAILS, energy)},
             mux_core_fJ=energy[-1] if mux else 0,
             total_fJ=energy.sum(), lane_mW=energy.sum()*c.gbps/1000,
             ideal_data_fJ=pwin[:2].sum(), ideal_clk_fJ=pwin[2], ideal_sel_fJ=pwin[3] if mux else 0,
             samples=len(t), warnings=log)
    return {k: float(f'{v:.9g}') if isinstance(v, float) else v for k, v in r.items()}


def extra():
    for skew in (0, -100, -50, 50):
        for traffic in ('random', 'quantized'):
            yield Case(series='mux', traffic=traffic, skew_ps=skew, mux=True)
    for pF in (.8, 3.2):
        yield Case(series='fine', pF=pF, step_ps=2)
    for offset in (-25, 25):
        yield Case(series='ref', ref_offset_mV=offset)
    for lane in (2, 4, 6):
        for traffic in ('random', 'quantized'):
            yield Case(series='lanes', lane=lane, traffic=traffic, byte_index=lane*10)


def save(name, rows):
    with (HERE / name).open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def run(c):
    r = analyze(c, *simulate(c))
    print(*(r[k] for k in ('series', 'traffic', 'gbps', 'pF', 'vio', 'skew_ps', 'errors',
                            'guard_errors', 'pad_margin_mV', 'valid_ps', 'pass_screen', 'total_fJ')),
          flush=True)
    return r


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--run', choices=('all', 'grid', 'extra'), default='all')
    args = parser.parse_args()
    base.fetch(CACHE)
    t0 = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        if args.run != 'extra':
            save('results.csv', list(pool.map(run, cases())))
        if args.run != 'grid':
            save('variants.csv', list(pool.map(run, extra())))
    print(f'Finished in {time.monotonic() - t0:.1f} s')
