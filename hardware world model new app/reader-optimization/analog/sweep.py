"""Direct coupled 8 to 64-wire transient sweeps with one shared forwarded clock."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import hashlib
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'reader-prototype' / 'analog'))
import analog as base

VOLTAGES = (1.2, 1.08, 1.00, .90, .80)
WIDTHS = (8, 16, 32, 64)
DUTY = 425/512
UI = 1000  # ps
RAILS = base.RAILS


@dataclass(frozen=True)
class Setup:
    design: str
    path: str
    traffic: str
    lanes: int
    swing_V: float
    slots: int = 6
    step_ps: int = 8
    disjoint: bool = False
    skew_ps: int = 165

    def circuit(self):
        light = self.design.startswith('light')
        return base.Case(name=self.design, swing_V=self.swing_V, step_ps=self.step_ps,
                         launch_skew_ps=self.skew_ps, fanout_fF=25,
                         board_pF=1.0 if light else 2.2,
                         joint_ohm=.03 if light else .1, joint_nH=.4 if light else 1.1,
                         joint_pF=.35 if light else 1., joint_coupling_pF=.02 if light else .06)

    @property
    def drive(self):
        return (1, 4, 16, 64) if self.design.endswith('reduced') else (1, 5, 25, 125)


@lru_cache(maxsize=512)
def traffic(case, group=0):
    # Six-slot screen uses five occupied slots, one empty. Longer checks use
    # the same credit accumulator as the digital reader, rotated to start busy.
    active = np.roll(np.diff(np.arange(case.slots+1)*425//512), -1).astype(bool)
    if case.slots == 6:
        active[:] = True
        active[-1] = False
    frames = np.zeros((case.slots, 10, 8), dtype=int)
    width = int(active.sum())
    end = width * (group+1 if case.disjoint else 1)
    frames[active] = base.stream(case.traffic, end).reshape(-1, 10, 8)[-width:]
    return frames.reshape(-1, 8), active


def deck(case):
    c = case.circuit()
    bits, _ = traffic(case)
    wire = base.route(c, case.path)
    # The reduced geometry also reduces adjacent coupling along the board.
    if case.design.startswith('light'):
        wire['adjacent_pF'] -= .06
    header = base.netlist(c, case.path, bits).split('Vi0 i0')[0]
    header = header.replace('Eight data lanes', f'{case.lanes} data lanes')
    lines = [header.rstrip()]
    m1, m2, m3, m4 = case.drive
    groups = [traffic(case, i)[0] for i in range(case.lanes//8)]
    for j in range(case.lanes + 1):
        clk = j == case.lanes
        rail = 'clk' if clk else 'data'
        load = c.fanout_fF * (case.lanes // 8 if clk else 1)
        symbol = 8 if clk else j % 8
        src = base.stimulus(bits if clk else groups[j//8], symbol, UI, c.swing_V, None, c.launch_skew_ps)
        lines.append(src.replace(f'Vi{symbol} i{symbol} ', f'Vi{j} i{j} '))
        lines.extend([
            f'Xta{j} i{j} a{j} tx_{rail} inv mult={m1}',
            f'Xtb{j} a{j} b{j} tx_{rail} inv mult={m2}',
            f'Xtc{j} b{j} c{j} tx_{rail} inv mult={m3}',
            f'Xtd{j} c{j} d{j} tx_{rail} inv mult={m4}',
            f'Rs{j} d{j} e{j} 12',
            f'Rline{j} e{j} f{j} {wire["line_R_ohm"]:.6g}',
            f'Lline{j} f{j} p{j} {wire["line_L_nH"]:.6g}n',
            f'Cg{j} p{j} 0 {wire["line_C_pF"]:.6g}p',
            f'Xra{j} p{j} r{j} rx_{rail} inv mult=1',
            f'Xrb{j} r{j} o{j} rx_{rail} inv mult=4',
            f'Cout{j} o{j} 0 {load}f',
        ])
        if j:
            lines.append(f'Cpair{j} p{j-1} p{j} {wire["adjacent_pF"]:.6g}p')
    observe = [f'i(v{r})' for r in RAILS] + [f'v({s}{j})' for s in 'po' for j in range(case.lanes + 1)]
    stop = base.PRE_PS + UI * (len(bits) + base.WARM + 3.5)
    lines += ['.control', 'set wr_singlescale', 'set numdgt=10',
              f'tran {c.step_ps}p {stop:.6f}p 0 {c.step_ps}p',
              'wrdata wave.dat ' + ' '.join(observe), 'quit', '.endc', '.end']
    return '\n'.join(lines) + '\n'


def run(cache, case, net):
    with tempfile.TemporaryDirectory(prefix='shared-clock-', dir='/tmp') as tmp:
        work = Path(tmp)
        base.prepare(cache, work)
        (work / 'wires.cir').write_text(net)
        process = subprocess.run(['ngspice', '-b', 'wires.cir'], cwd=tmp, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, timeout=600)
        if process.returncode or 'ngspice-47 done' not in process.stdout or not (work/'wave.dat').exists():
            raise RuntimeError(f'{case}\n{process.stdout[-1500:]}')
        wave = np.loadtxt(work / 'wave.dat')
        if wave.shape[1] != 5 + 2*(case.lanes+1) or not np.isfinite(wave).all():
            raise ValueError('Malformed waveform')
        notes = ' | '.join(sorted(set(re.findall(r'Warning:.*', process.stdout))))
        return wave, notes


def measure(case, wave, note, key):
    n = case.lanes
    c = case.circuit()
    bits, active = traffic(case)
    t = wave[:, 0] * 1e12
    start = base.PRE_PS + base.WARM * UI
    powers = -case.swing_V * wave[:, 1:5]
    # Source work (pJ) in each complete 10 UI slot, integrated on the adaptive grid.
    times = start + np.arange(len(active)+1) * 10 * UI
    energy = np.array([base.integrate(t, powers, a, b) for a, b in zip(times, times[1:])])
    # 1 pJ per 10 ns = 0.1 mW. Slots are labeled by launched header.
    busy = energy[active].mean(axis=0) * .1
    empty = energy[~active].mean(axis=0) * .1
    target = busy*DUTY + empty*(1-DUTY)
    path = base.route(c, case.path)
    if case.design.startswith('light'):
        path['adjacent_pF'] -= .06
    row = dict(design=case.design, path=case.path, traffic=case.traffic,
               lanes=n, disjoint=int(case.disjoint), swing_V=c.swing_V, extrapolated_voltage=int(c.swing_V < 1.08),
               nominal_tt_supply=int(c.swing_V == 1.20), step_ps=c.step_ps,
               launch_skew_ps=c.launch_skew_ps, drive_mult=case.drive[-1],
               data_rx_fF=c.fanout_fF, clock_rx_fF=c.fanout_fF*(n//8),
               **path, slots=len(active), occupied_slots=int(active.sum()),
               offered_bits=int(active.sum())*n*8, points=len(t),
               static_mW=base.integrate(t, powers, 500, 1500).sum(),
               occupied_mW=busy.sum(), idle_slot_mW=empty.sum(),
               simulated_mW=energy.sum()/(10*len(active)),
               target_mW=target.sum(), target_mW_per8=target.sum()*8/n)
    for i, r in enumerate(RAILS):
        row[r + '_mW'] = target[i]
        row[r + '_occupied_pJ'] = energy[active, i].sum()
        row[r + '_idle_pJ'] = energy[~active, i].sum()
    # Every octet is inspected against the same received clock. No independent deskew.
    for name, index in [('pad', 5), ('rx', 6+n)]:
        bundle = wave[:, index:index+n+1]/case.swing_V
        info = [base.margins(t, bundle[:, [*range(i, i+8), n]], traffic(case,i//8)[0], UI)
                for i in range(0, n, 8)]
        valid = all(g is not None for g in info)
        row[name + '_clock_ok'] = int(valid)
        row[name + '_misses'] = sum(g['misses'] for g in info) if valid else None
        for k in ('margin', 'clock_margin'):
            row[name + '_' + k + '_mV'] = (min(g[k] for g in info)*1000*case.swing_V
                                           if valid else None)
        for k in ('min_delay_ps', 'max_delay_ps', 'data_before_ps', 'data_after_ps'):
            fn = max if k == 'max_delay_ps' else min
            row[name + '_' + k] = fn(g[k] for g in info) if valid else None
        section = bundle[(t >= start) & (t < times[-1])]
        row[name + '_clock_min_V'] = section[:, -1].min()*case.swing_V
        row[name + '_clock_max_V'] = section[:, -1].max()*case.swing_V
        if name == 'pad':
            row['min_pad_V'] = section.min()*case.swing_V
            row['max_pad_V'] = section.max()*case.swing_V
    good = row['rx_misses'] == 0
    guard = good and row['pad_misses'] == 0 and all(
        row[p + suffix] >= 0 for p in ('rx', 'pad') for suffix in ('_margin_mV', '_clock_margin_mV'))
    row['guard_pass'] = int(guard)
    row['qualified'] = int(guard and not row['extrapolated_voltage'])
    row['verified_bits'] = row['offered_bits'] if good else 0
    row['simulated_Gbps'] = row['verified_bits'] / (10*len(active))
    row['target_Gbps'] = n * .8 * DUTY if good else 0
    row['target_pJ_bit'] = row['target_mW']/row['target_Gbps'] if good else None
    row['dynamic_pJ_bit'] = ((row['target_mW']-row['static_mW'])/row['target_Gbps']
                             if good else None)
    row['deck_sha256'] = key
    row['warning'] = note
    return row


def main_cases():
    for n in WIDTHS:
        for v in VOLTAGES:
            for tag in ('random', 'quantized'):
                yield Setup('nominal', 'C', tag, n, v)


def narrow_cases():
    for design, path in (('nominal', 'B'), ('light_reduced', 'C'), ('light', 'C')):
        for v in VOLTAGES:
            for tag in ('random', 'quantized'):
                yield Setup(design, path, tag, 8, v)


def wider_cases():
    for cfg, path, n, voltages in [
        ('light_reduced', 'C', 64, [1.08, 1.20]),
        ('light_reduced', 'C', 32, [1.08, 1.20, .90]),
        ('light_reduced', 'C', 16, [1.08, 1.20]),
        ('light_reduced', 'B', 32, [1.08, 1.20]),
    ]:
        for v in voltages:
            for tag in ('random', 'quantized'):
                yield Setup(cfg, path, tag, n, v)


def confirmation_cases():
    for tag in ('random', 'quantized'):
        for v in (1.08, 1.2):
            yield Setup('light_reduced', 'C', tag, 64, v, disjoint=True)
            yield Setup('light_reduced', 'C', tag, 32, v, slots=13, disjoint=True)
        yield Setup('light_reduced', 'C', tag, 8, 1.08, step_ps=4)


def late_cases():
    for n, delay in ((32, 200), (64, 250), (64, 300)):
        for v in (1.08, 1.2):
            yield Setup('light_reduced', 'C', 'random', n, v, skew_ps=delay)


def write(name, rows):
    with (HERE / name).open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v, '.10g') if isinstance(v, float) else v
                        for k, v in row.items()})


def paired(rows):
    pairs = {}
    for row in rows:
        index = tuple(row[k] for k in ('design', 'lanes', 'swing_V', 'traffic'))
        pairs.setdefault(index, {})[row['path']] = row
    for (design, n, v, tag), group in pairs.items():
        if len(group) != 2:
            continue
        b, c = group['B'], group['C']
        good = bool(b['verified_bits'] and c['verified_bits'])
        yield dict(design=design, lanes=n, swing_V=v, traffic=tag,
                   extrapolated_voltage=b['extrapolated_voltage'],
                   B_mW_per8=b['target_mW_per8'], C_mW_per8=c['target_mW_per8'],
                   C_minus_B_mW_per8=c['target_mW_per8']-b['target_mW_per8'],
                   C_minus_B_pJ_bit=c['target_pJ_bit']-b['target_pJ_bit'] if good else None,
                   guard_pass=int(b['guard_pass'] and c['guard_pass']))


def execute(cache, workers, quick=False, runner=run):
    def solve(case):
        net = deck(case)
        key = hashlib.sha256(net.encode()).hexdigest()
        wave, note = runner(cache, case, net)
        return measure(case, wave, note, key)

    if quick:
        examples = [Setup('nominal', 'C', 'random', 8, 1.2),
                    Setup('light_reduced', 'C', 'quantized', 8, 1.08)]
    else:
        examples = [*main_cases(), *narrow_cases(), *wider_cases()]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(solve, examples))
        if quick:
            for row in rows:
                print(row['design'], row['traffic'], row['target_mW_per8'], row['guard_pass'])
            return
        checks = list(pool.map(solve, confirmation_cases()))
        late = list(pool.map(solve, late_cases()))
    write('results.csv', rows)
    write('pairs.csv', list(paired(rows)))
    write('confirmation.csv', checks)
    write('late.csv', late)
    print(f'{len(rows)} primary runs, {len(checks)} sensitivity checks')
    print('Failed guard:', sum(not r['guard_pass'] for r in rows), 'of', len(rows))
    print('Additional skew checks:', len(late))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--models', type=Path, help='Optional external ICsprout55 cache')
    parser.add_argument('--quick', action='store_true', help='Run two examples without overwriting tables')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='sharedclock-model-', dir='/tmp') as tmp:
        store = args.models or Path(tmp)
        if store.resolve().is_relative_to(HERE.parents[1]):
            parser.error('Keep PDK dependencies outside the project')
        base.fetch(store)
        execute(store, args.workers, args.quick)
