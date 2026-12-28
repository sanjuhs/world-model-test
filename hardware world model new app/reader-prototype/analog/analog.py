"""8 data wires and one inverted SDR strobe. All file paths relative to this file."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, asdict
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
PAYLOADS = HERE.parents[1] / 'experiments/data/slice_payloads.csv'
REV = 'c8af27462417697b366abfd0d438295e0a8517e6'
URL = f'https://raw.githubusercontent.com/openecos-projects/icsprout55-pdk/{REV}/community/pr-58/model/ngspice/'
LIB = 'ICsprout_55LLULP1225_V1p1_hsp.lib'
WRAP = 'model_wrapper1_hsp.lib'
HASHES = {
    LIB: '6379536f1c47c38fb2a4aa0013390c115a385d8b13632492b27a67023e62eb79',
    WRAP: '3e2eb321be1c8c2a9d7a2eedba01a699e4ea59aed56ee5cd87815a86cc106f7b',
    'mos/nsvt.mdl': 'e19662f557788b2e0c1333f11c040e4d0d105feb070f5570c974c36178990667',
    'mos/psvt.mdl': '99e5de590ce5ea6833fdd0a8359062f0ae232cbabe6263da5d2ecd769511331d',
}
RAILS = ['tx_data', 'rx_data', 'tx_clk', 'rx_clk']
TARGET_GBPS = 5.3125
PRE_PS = 5000
WARM = 10
NBYTES = 8


def fetch(cache):
    """Verify the four public model dependencies. Keep originals outside this tree."""
    for name, expected in HASHES.items():
        target = cache / name
        if not target.is_file():
            target.parent.mkdir(exist_ok=True, parents=True)
            src = subprocess.check_output(['curl', '-fsSL', '--retry', '3', URL + name])
            if hashlib.sha256(src).hexdigest() != expected:
                raise RuntimeError(f'Unexpected model checksum for {name}')
            target.write_bytes(src)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Wrong cached model checksum for {name}')


def prepare(cache, work):
    """Load just the SVT transistors. Avoid unused PDK dependencies."""
    (work / '.spiceinit').write_text('set ngbehavior=hsa\nset num_threads=1\n')
    for name in HASHES:
        f = work / name
        f.parent.mkdir(exist_ok=True, parents=True)
        data = (cache / name).read_bytes()
        if name == WRAP:
            data = b'* Temporary copy omitting unused non-SVT include directives.\n' + b''.join(
                line for line in data.splitlines(True)
                if not line.upper().startswith(b'.INC ') or b'svt.mdl' in line)
        f.write_bytes(data)


@dataclass(frozen=True)
class Case:
    name: str = 'typical'
    raw_Gbps: float = 1.0
    swing_V: float = 1.2
    corner: str = 'tt'
    temp_C: int = 27
    joint_ohm: float = 0.10
    joint_nH: float = 1.1
    joint_pF: float = 1.0
    joint_coupling_pF: float = 0.06
    board_pF: float = 2.20
    step_ps: float = 8.0
    launch_skew_ps: int = 0
    fanout_fF: int = 5


BASE = Case()
CASES = [
    BASE,
    Case('low_RLC', joint_ohm=.03, joint_nH=.40, joint_pF=.35, joint_coupling_pF=.02),
    Case('high_RLC', joint_ohm=1, joint_nH=2.8, joint_pF=3.5, joint_coupling_pF=.35),
    Case('slow_rate', raw_Gbps=.8),
    Case('fast_rate', raw_Gbps=1.5),
    Case('double_rate', raw_Gbps=2.0),
    Case('low_supply', swing_V=1.08),
    Case('high_supply', swing_V=1.32),
    Case('light_board', board_pF=1.0),
    Case('heavy_board', board_pF=4.5),
    Case('slow_hot', corner='ss', swing_V=1.08, temp_C=85),
    Case('fast_cold', corner='ff', swing_V=1.32, temp_C=0),
    Case('fine_step', step_ps=4),
    Case('long_trace'),
    Case('skew_only', launch_skew_ps=150),
    Case('skew_and_load', launch_skew_ps=150, fanout_fF=15),
    Case('skew_stress', launch_skew_ps=350, fanout_fF=15),
    Case('estimated_wiring', launch_skew_ps=165, fanout_fF=25),
    Case('heavy_fast', raw_Gbps=2, board_pF=4.5),
    Case('hot_heavy', corner='ss', swing_V=1.08, temp_C=85, joint_ohm=1,
         joint_nH=2.8, joint_pF=3.5, joint_coupling_pF=.35, board_pF=4.5),
]


def stream(tag, nbytes=NBYTES):
    with PAYLOADS.open() as f:
        rows = [row for row in csv.DictReader(f) if row['traffic'] == tag][:nbytes]
    if len(rows) != nbytes or [int(r['byte_index']) for r in rows] != list(range(nbytes)):
        raise ValueError('Payload byte sequence missing')
    words = np.array([[int(row[f'lane{x}']) for x in range(8)] for row in rows])
    data = ((words[:, None, :] >> np.arange(8)[None, :, None]) & 1)
    headers = np.broadcast_to(np.array([0, 1])[None, :, None], (nbytes, 2, 8))
    return np.concatenate((headers, data), axis=1).reshape(-1, 8)


def stimulus(bits, wire, ui, swing, context, skew):
    # DC low, DC high, warm-up, replay window, suffix to capture delayed clock.
    before, after = context if context is not None else (bits[-WARM:], bits[:4])
    expanded = np.concatenate((before, bits, after))
    if wire == 8:
        seq = np.tile([0, 1], len(expanded))
        spacing = ui / 2
    else:
        seq = expanded[:, wire]
        spacing = ui
    points = [f'Vi{wire} i{wire} 0 PWL(0 0 1990p 0 2010p {swing}']
    prev = 1
    for index, level in enumerate(seq):
        if level != prev:
            t = PRE_PS + spacing * index + (skew if wire < 8 else 0)
            points.append(f'+ {t-10:.6f}p {prev*swing} {t+10:.6f}p {level*swing}')
            prev = level
    return '\n'.join(points) + ')'


def route(c, path):
    extra = int(path == 'C')
    return dict(line_R_ohm=.2 + extra*c.joint_ohm, line_L_nH=.9 + extra*c.joint_nH,
                line_C_pF=c.board_pF + extra*c.joint_pF,
                adjacent_pF=.12 + extra*c.joint_coupling_pF)


def netlist(c, path, bits, context=None):
    ui = 1000 / c.raw_Gbps
    wire = route(c, path)
    stop = PRE_PS + ui * (len(bits) + WARM + 3.5)
    lines = [
        '* Eight data lanes plus a forwarded SDR clock. ICsprout55 SVT.',
        f".lib '{LIB}' {c.corner}_mos_pre",
        f'.temp {c.temp_C}', '.options reltol=0.001 abstol=1p vntol=1u method=trap',
        '.subckt inv a y rail mult=1',
        'Xn y a 0 0 nm1p2_svt_lp w=360n l=60n mr=mult',
        'Xp y a rail rail pm1p2_svt_lp w=720n l=60n mr=mult',
        '.ends inv',
    ]
    for rail in RAILS:
        lines.append(f'V{rail} {rail} 0 {c.swing_V}')
    for j in range(9):
        rail = 'clk' if j == 8 else 'data'
        lines.append(stimulus(bits, j, ui, c.swing_V, context, c.launch_skew_ps))
        lines.extend([
            f'Xta{j} i{j} a{j} tx_{rail} inv mult=1',
            f'Xtb{j} a{j} b{j} tx_{rail} inv mult=5',
            f'Xtc{j} b{j} c{j} tx_{rail} inv mult=25',
            f'Xtd{j} c{j} d{j} tx_{rail} inv mult=125',
            f'Rs{j} d{j} e{j} 12',
            f'Rline{j} e{j} f{j} {wire["line_R_ohm"]:.6g}',
            f'Lline{j} f{j} p{j} {wire["line_L_nH"]:.6g}n',
            f'Cg{j} p{j} 0 {wire["line_C_pF"]:.6g}p',
            f'Xra{j} p{j} r{j} rx_{rail} inv mult=1',
            f'Xrb{j} r{j} o{j} rx_{rail} inv mult=4',
            f'Cout{j} o{j} 0 {c.fanout_fF}f',
        ])
        if j:
            lines.append(f'Cpair{j} p{j-1} p{j} {wire["adjacent_pF"]:.6g}p')
    observe = [f'i(v{r})' for r in RAILS] + [f'v({s}{j})' for s in 'po' for j in range(9)]
    lines += ['.control', 'set wr_singlescale', 'set numdgt=12',
              f'tran {c.step_ps}p {stop:.6f}p 0 {c.step_ps}p',
              'wrdata wave.dat ' + ' '.join(observe), 'quit', '.endc', '.end']
    return '\n'.join(lines) + '\n'


def simulate(cache, c, path, bits, context=None):
    deck = netlist(c, path, bits, context)
    with tempfile.TemporaryDirectory(prefix='reader-spice-', dir='/tmp') as tmp:
        work = Path(tmp)
        prepare(cache, work)
        (work / 'board.sp').write_text(deck)
        run = subprocess.run(['ngspice', '-b', 'board.sp'], cwd=tmp, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, timeout=180)
        if run.returncode or not (work / 'wave.dat').is_file() or 'ngspice-47 done' not in run.stdout:
            raise RuntimeError(f'{c.name} {path}\n{run.stdout[-2000:]}')
        wave = np.loadtxt(work / 'wave.dat')
        if (not np.isfinite(wave).all() or wave.shape[1] != 23 or
                np.any(np.diff(wave[:, 0]) <= 0)):
            raise RuntimeError('Invalid waveform')
        warnings = sorted(set(re.findall(r'Warning:.*', run.stdout)))
        if any(x not in ['Warning: Dvt0 = -0.57 is negative.'] for x in warnings):
            print('Additional model warning:', warnings, flush=True)
        log = ' | '.join(warnings)
        return wave, log, run.stdout


def tasks():
    for c in CASES:
        for path in ('B', 'C'):
            yield c, path, 'park', np.zeros((10, 8), dtype=int)
            for tag in ('random', 'quantized'):
                yield c, path, tag, stream(tag, 32 if c.name == 'long_trace' else NBYTES)


def scheduled(tag, mode):
    words = stream(tag, 425).reshape(425, 10, 8)
    if mode == 'full':
        return words.reshape(-1, 8)
    occupied = np.diff(np.arange(513) * 425 // 512).astype(bool)
    result = np.zeros((512, 10, 8), dtype=int)
    result[occupied] = words
    return result.reshape(-1, 8)


def chunks():
    for mode in ('target', 'full'):
        for tag in ('random', 'quantized'):
            for path in ('B', 'C'):
                trace = scheduled(tag, mode)
                for start in range(0, len(trace), 320):
                    part = trace[start:start+320]
                    end = start + len(part)
                    before = trace[np.arange(start-WARM, start) % len(trace)]
                    after = trace[np.arange(end, end+4) % len(trace)]
                    yield mode, tag, path, start, part, (before, after)


def integrate(t, values, a, b):
    """Trapezoidal quadrature with interpolated window boundaries."""
    body = (t > a) & (t < b)
    if t[0] > a or t[-1] < b:
        raise ValueError('Transient shorter than integration window')
    ts = np.r_[a, t[body], b]
    return np.array([np.trapezoid(np.r_[np.interp(a, t, x), x[body], np.interp(b, t, x)], ts)
                     for x in values.T])


def rising(t, v):
    idx = np.where((v[:-1] < .5) & (v[1:] >= .5))[0]
    return t[idx] + (.5-v[idx])*(t[idx+1]-t[idx])/(v[idx+1]-v[idx])


def margins(t, signals, bits, ui):
    """Capture on actual rising forwarded-clock crossings, without per-lane retiming."""
    strobe = signals[:, 8]
    edge = rising(t, strobe)
    # Ignore the DC-high setup transition. Require one edge per launch, including warm-up.
    edge = edge[edge >= PRE_PS]
    n = len(bits)
    launch = PRE_PS + ui * (.5 + np.arange(n + WARM))
    if len(edge) < len(launch):
        return None
    delay = edge[:len(launch)] - launch
    if delay.min() < 0 or delay.max() >= ui or np.any(np.abs(np.diff(delay)) > .45*ui):
        return None
    edge = edge[WARM:WARM+n]
    sample = edge[:, None] + np.linspace(-.1, .1, 21)[None, :] * ui
    eye = np.stack([np.interp(sample, t, vec) for vec in signals[:, :8].T], axis=2)
    violations = (eye[:, 10] >= .5) != bits
    margin = np.min(np.where(bits[:, None, :], eye - .70, .30 - eye))
    clk_margin = min(np.min(np.interp(edge + .25 * ui, t, strobe) - .70),
                     np.min(.30 - np.interp(edge + .75 * ui, t, strobe)))
    # Distances to actual data threshold crossings, before subtracting any flop requirement.
    crossings = np.sort(np.concatenate([rising(t, signal) for v in signals[:, :8].T
                                        for signal in (v, 1-v)]))
    ix = np.searchsorted(crossings, edge)
    before, after = (ix > 0), (ix < len(crossings))
    lead = (edge[before] - crossings[ix[before] - 1]).min() if before.any() else None
    trail = (crossings[ix[after]] - edge[after]).min() if after.any() else None
    return dict(misses=int(violations.sum()), margin=margin, clock_margin=clk_margin,
                data_before_ps=lead, data_after_ps=trail,
                min_delay_ps=delay[WARM:].min(), max_delay_ps=delay[WARM:].max())


def analyze(c, path, bits, wave):
    t = wave[:, 0] * 1e12
    ui = 1000 / c.raw_Gbps
    begin = PRE_PS + WARM * ui
    duration = len(bits) * ui
    end = begin + duration
    rails = -c.swing_V * wave[:, 1:5]  # W times ps yields pJ
    energy = integrate(t, rails, begin, end)
    static = integrate(t, rails, 500, 1500)  # 1 ns in pJ gives mW
    active = energy * 1000 / duration
    by_slot = bits.reshape(-1, 10, 8)
    active_slots = by_slot[:, 1, 0].sum()
    offered = int(active_slots * 64)
    row = dict(path=path, **route(c, path), slots=len(by_slot), active_slots=active_slots,
               offered_bits=offered, duration_ps=duration, idle_mW=static.sum(),
               active_mW=active.sum(), **{r + '_mW': p for r, p in zip(RAILS, active)},
               **{r + '_pJ': e for r, e in zip(RAILS, energy)})
    within = (t >= begin) & (t < end)
    for i, name in ((5, 'pad'), (14, 'rx')):
        sig = wave[:, i:i+9] / c.swing_V
        info = margins(t, sig, bits, ui)
        row[name + '_clock_ok'] = int(info is not None)
        row[name + '_misses'] = info['misses'] if info else None
        for k in ('margin', 'clock_margin'):
            row[f'{name}_{k}_mV'] = info[k] * c.swing_V * 1000 if info else None
        for k in ('min_delay_ps', 'max_delay_ps', 'data_before_ps', 'data_after_ps'):
            row[f'{name}_{k}'] = info[k] if info else None
        if name == 'pad':
            row['min_pad_V'] = sig[within].min() * c.swing_V
            row['max_pad_V'] = sig[within].max() * c.swing_V
    good = row['rx_misses'] == 0
    row['verified_bits'] = offered if good else 0
    row['guard_pass'] = int(good and row['pad_misses'] == 0 and
                            all(row[p + m] >= 0 for p in ('rx', 'pad')
                                for m in ('_margin_mV', '_clock_margin_mV')))
    row['verified_Gbps'] = 1e3 * row['verified_bits'] / duration
    row['active_pJ_bit'] = energy.sum() / offered if good and offered else None
    row['dynamic_pJ_bit'] = ((energy.sum() - row['idle_mW'] * duration / 1000) / offered
                            if good and offered else None)
    return row


def write(name, rows):
    with (HERE / name).open('w', newline='') as f:
        csvout = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        csvout.writeheader()
        for row in rows:
            csvout.writerow({k: format(v, '.10g') if isinstance(v, float) else v
                             for k, v in row.items()})


def results(sweeps):
    """Account for the 425/512 duty explicitly. No credit for invalid captures."""
    parks = {(c.name, path): row for c, path, tag, row in sweeps if tag == 'park'}
    rows = []
    for c, path, tag, x in sweeps:
        if tag == 'park':
            continue
        parked = parks[c.name, path]
        duty = TARGET_GBPS / (c.raw_Gbps * 6.4)
        feasible = duty <= 1 and x['verified_bits'] == x['offered_bits']
        row = dict(case=c.name, traffic=tag, **{k: v for k, v in asdict(c).items() if k != 'name'},
                   **x, parked_clock_mW=parked['active_mW'], parked_guard_pass=parked['guard_pass'],
                   target_duty=duty if duty <= 1 else None)
        gated = x['idle_mW'] * (1-duty) + x['active_mW'] * duty
        running = parked['active_mW'] * (1-duty) + x['active_mW'] * duty
        row.update(gated_target_mW=gated if feasible else None,
                   clock_on_target_mW=running if feasible else None,
                   qualified_at_target=int(feasible and x['guard_pass'] and parked['guard_pass']))
        rows.append(row)
    return rows


def summarize(rows, parks):
    """Combine contiguous simulated chunks by integrated energy and verified bits."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row['mode'], row['traffic'], row['path']), []).append(row)
    totals = []
    for (mode, tag, path), group in grouped.items():
        ui_count = 5120 if mode == 'target' else 4250
        assert [x['start_UI'] for x in group] == list(range(0, ui_count, 320))
        merged = dict(mode=mode, traffic=tag, path=path)
        for key in ('slots', 'active_slots', 'duration_ps', 'offered_bits', 'verified_bits'):
            merged[key] = sum(x[key] for x in group)
        for rail in RAILS:
            energy = sum(x[rail + '_pJ'] for x in group)
            merged[rail + '_pJ'] = energy
            merged[rail + '_mW'] = energy * 1000 / merged['duration_ps']
        for key in ('guard_pass', 'pad_clock_ok', 'rx_clock_ok', 'pad_margin_mV',
                    'pad_clock_margin_mV', 'rx_margin_mV', 'rx_clock_margin_mV',
                    'min_pad_V', 'rx_min_delay_ps', 'rx_data_before_ps', 'rx_data_after_ps'):
            values = [x[key] for x in group]
            merged[key] = min(values) if None not in values else None
        for key in ('max_pad_V', 'rx_max_delay_ps'):
            values = [x[key] for x in group]
            merged[key] = max(values) if None not in values else None
        merged['idle_mW'] = group[0]['idle_mW']
        merged['parked_clock_mW'] = parks[path]['active_mW']
        merged['active_mW'] = sum(merged[r + '_mW'] for r in RAILS)
        merged['verified_Gbps'] = 1000 * merged['verified_bits'] / merged['duration_ps']
        rate = merged['verified_Gbps']
        merged['active_pJ_bit'] = merged['active_mW'] / rate if rate else None
        dyn = merged['active_mW'] - merged['idle_mW']
        merged['dynamic_pJ_bit'] = dyn / rate if rate else None
        totals.append(merged)
    for row in totals:
        def power_at(mode, path):
            return next(x['active_mW'] for x in totals if x['traffic'] == row['traffic']
                        and x['mode'] == mode and x['path'] == path)

        delta = power_at(row['mode'], 'C') - power_at(row['mode'], 'B')
        row['C_minus_B_mW'] = delta
        row['C_minus_B_pJ_bit'] = delta / row['verified_Gbps'] if row['verified_Gbps'] else None
        f = row['active_slots'] / row['slots']
        row['clock_on_est_mW'] = f * power_at('full', row['path']) + (1-f)*row['parked_clock_mW']
        row['actual_minus_est_mW'] = row['active_mW'] - row['clock_on_est_mW']
    return totals


def execute(cache, workers, runner=simulate, short=False):
    """Simulate unique decks once, including an idle-clock replay for each path."""
    jobs = {}
    sweeps, scheduled_jobs = [], []

    def register(c, path, bits, context=None):
        key = hashlib.sha256(netlist(c, path, bits, context).encode()).hexdigest()
        jobs.setdefault(key, (c, path, bits, context))
        return key

    for c, path, tag, bits in tasks():
        if short and c != BASE:
            continue
        sweeps.append((c, path, tag, register(c, path, bits)))
    if not short:
        for mode, tag, path, start, bits, context in chunks():
            scheduled_jobs.append((mode, tag, path, start, register(BASE, path, bits, context)))
    example = next(x for c, path, tag, x in sweeps if c == BASE and path == 'C' and tag == 'random')

    def job(key):
        c, path, bits, context = jobs[key]
        wave, note, text = runner(cache, c, path, bits, context)
        if key == example:
            # Raw operating point and warnings, without progress chatter.
            lines = [s.rstrip() for s in text.splitlines()
                     if 'Reference value' not in s and s.strip()]
            (HERE / 'example.log').write_text('\n'.join(lines) + '\n')
            (HERE / 'example.cir').write_text(netlist(c, path, bits))
            t0 = (PRE_PS + WARM*1000) * 1e-12
            data = wave[(wave[:, 0] >= t0) & (wave[:, 0] < t0 + 10e-9)].copy()
            data[:, 0] = (data[:, 0]-t0) * 1e12
            header = ['ps'] + [r + '_A' for r in RAILS] + [
                f'{kind}{lane}_V' for kind in ('pad', 'rx') for lane in range(9)]
            np.savetxt(HERE / 'frame.csv', data, fmt='%.9g', delimiter=',',
                       header=','.join(header), comments='')
        raw = analyze(c, path, bits, wave)
        record = dict(deck_sha256=key, engine='ngspice-47', samples=len(wave), warning=note)
        return key, (raw, record)

    with ThreadPoolExecutor(workers) as pool:
        outputs = dict(pool.map(job, jobs))
    if short:
        for c, path, tag, key in sweeps:
            row = outputs[key][0]
            print(c.name, path, tag, row['active_mW'], row['verified_bits'], row['guard_pass'])
        return
    write('runs.csv', [log for row, log in outputs.values()])
    regular = [(c, p, tag, dict(**outputs[key][0], deck_sha256=key))
               for c, p, tag, key in sweeps]
    write('results.csv', results(regular))
    write('parked.csv', [dict(case=c.name, **row) for c, p, tag, row in regular if tag == 'park'])
    parks = {p: row for c, p, tag, row in regular if tag == 'park' and c == BASE}
    pieces = [dict(mode=m, traffic=tag, start_UI=start, deck_sha256=key, **outputs[key][0])
              for m, tag, p, start, key in scheduled_jobs]
    write('chunks.csv', pieces)
    total = summarize(pieces, parks)
    write('schedule.csv', total)
    for x in total:
        print(x['mode'], x['traffic'], x['path'], f"{x['active_mW']:.4f} mW",
              x['verified_bits'], 'verified bits', 'guard', x['guard_pass'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--models', type=Path, help='Optional external model cache')
    parser.add_argument('--quick', action='store_true', help='Run six nominal checks only')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='reader-ics55-', dir='/tmp') as temporary:
        store = args.models or Path(temporary)
        if store.resolve().is_relative_to(HERE.parents[1]):
            parser.error('Keep third-party model files outside this project')
        fetch(store)
        execute(store, args.workers, short=args.quick)
