"""Periodic signal and supply-work model for an eight-wire cartridge coupon.

Run with python slice.py. Units throughout are ps, pF, ohms, nH, V and pJ.
All electrical values are scenario inputs. No measured channel data is used.
"""
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parent
LANES = 8
SEED = 120512
BYTE_COUNT = 1024  # per wire
EFF = 0.8
TARGET_GBPS = 5
BUDGET_MW = 7.8125
RATES = (0.5, 0.78125, 1, 1.25, 1.5, 2, 2.5, 3, 4)
PHASE = np.linspace(0, 1, 101)
CENTER = 50
LAGS = 80


@dataclass(frozen=True)
class Channel:
    drive_ohm: float
    series_ohm: float  # additional series resistance beyond the driver
    L_nH: float
    C_pF: float  # shunt load, excluding neighbor coupling
    mutual_pF: float  # between each adjacent pair
    V: float

    def capacitance(self):
        incidence = np.diff(np.eye(LANES), axis=0)
        return self.C_pF * np.eye(LANES) + self.mutual_pF * np.einsum('ji,jk->ik', incidence, incidence)


def fixtures(drive=45, swing=0.8, contact_r=0.10, contact_l=1.1,
             contact_c=1.0, contact_mutual=0.06):
    local = Channel(45, 0.05, 0.10, 0.25, 0.01, 0.8)
    fixed = Channel(drive, 0.20, 0.90, 2.20, 0.12, swing)
    removable = replace(fixed, series_ohm=fixed.series_ohm + contact_r,
                        L_nH=fixed.L_nH + contact_l, C_pF=fixed.C_pF + contact_c,
                        mutual_pF=fixed.mutual_pF + contact_mutual)
    return dict(A=local, B=fixed, C=removable)


CASES = {
    'nominal': fixtures(),
    'light_contact': fixtures(contact_c=0.35),
    'heavy_contact': fixtures(contact_c=3.5),
    'higher_R': fixtures(contact_r=1.0),
    'higher_L': fixtures(contact_l=2.8),
    'coupled': fixtures(contact_mutual=0.35),
    'strong_drive': fixtures(drive=30),
    'weak_drive': fixtures(drive=65),
    'low_swing': fixtures(swing=0.6),
    'high_swing': fixtures(swing=1.0),
    'stacked': fixtures(drive=65, contact_r=1.0, contact_l=2.8,
                        contact_c=3.5, contact_mutual=0.35),
}


def traffic():
    """Two fixed payloads in time-major order, serialized low bit first."""
    rng = np.random.default_rng(SEED)
    shape = (BYTE_COUNT, LANES)
    uniform = rng.integers(0, 256, size=shape, dtype=np.uint8)
    rho = 0.84
    noise = rng.standard_normal((2 * BYTE_COUNT + 64, LANES))
    z = lfilter([np.sqrt(1 - rho**2)], [1, -rho], noise, axis=0)[64:]
    signed = np.clip(np.rint(z * 2), -8, 7).astype(np.int16)
    nibbles = (signed & 15).astype(np.uint8)
    packed = nibbles[::2] | (nibbles[1::2] << 4)
    for name, raw in [('random', uniform), ('quantized', packed)]:
        bits = np.unpackbits(raw[:, None, :], axis=1, bitorder='little')
        header = np.broadcast_to(np.array([0, 1])[None, :, None],
                                 (BYTE_COUNT, 2, LANES))
        framed = np.concatenate([header, bits], axis=1)
        yield name, bits.reshape(-1, LANES).astype(float), framed.reshape(-1, LANES).astype(float)


def payload_rows():
    for tag, bits, _ in traffic():
        octets = np.packbits(bits.astype(np.uint8), axis=0, bitorder='little')
        for index, row in enumerate(octets):
            yield dict(traffic=tag, byte_index=index,
                       **{f'lane{i}': value for i, value in enumerate(row)})


def step(t_ps, cap_pF, ch):
    """Voltage step, normalized to swing, in each eigenmode of the C matrix."""
    # L[pH] C[pF] has units ps^2. R[ohm] C[pF] has units ps.
    inductance = ch.L_nH * 1000
    alpha = (ch.drive_ohm + ch.series_ohm) / (2 * inductance)
    d = np.lib.scimath.sqrt(alpha**2 - 1 / (inductance * cap_pF))
    t = np.asarray(t_ps)[..., None]
    # Repeated poles are handled by the critically damped limit.
    a, b = -alpha + d, -alpha - d
    repeated = np.abs(d) < 1e-12
    tail = (a * np.exp(b * t) - b * np.exp(a * t)) / np.where(repeated, 1, 2 * d)
    return 1 - np.where(repeated, (1 + alpha * t) * np.exp(-alpha * t), tail.real)


def channel_response(ch, rate):
    """Return pulse taps by phase, history and mode, plus worst-case margins."""
    cap, q = np.linalg.eigh(ch.capacitance())
    t = (PHASE[:, None] + np.arange(LAGS)) * (1000 / rate)
    s = step(t, cap, ch)
    if np.max(np.abs(1 - s[:, -3:])) > 1e-12:
        raise ValueError('Increase LAGS for this channel')
    taps = np.diff(s, axis=1, prepend=0)
    # For every possible binary history, maximize v for a current zero.
    # Each positive tap can independently be set high, except the forced bit.
    h = np.einsum('pjk,ik,lk->pjil', taps, q, q)
    direct = np.diagonal(h[:, 0], axis1=1, axis2=2)
    high_zero = np.maximum(h, 0).sum(axis=(1, 3)) - np.maximum(direct, 0)
    # Complementary data give min one = 1 - max zero by symmetry and DC gain.
    margin = 0.30 - high_zero.max(axis=1)
    return cap, q, taps, margin


def periodic_response(modal, taps):
    """Circular convolution with a causal pulse train, in the modal basis."""
    n = len(modal)
    if n < len(taps):
        raise ValueError('Trace must span at least LAGS wire symbols')
    spectrum = np.fft.rfft(modal, axis=0)
    kernel = np.fft.rfft(taps, n=n, axis=0)
    return np.fft.irfft(spectrum * kernel, n=n, axis=0)


def replay(bits, useful_count, ch, response):
    cap, q, taps, _ = response
    modes = np.einsum('ij,jk->ik', bits, q) * ch.V
    samples = np.einsum('ij,kj->ik', periodic_response(modes, taps[CENTER]), q)
    end_v = periodic_response(modes, taps[-1])
    # Constant source levels per UI. Integral i dt = C(v_end - v_start).
    dq = (end_v - np.roll(end_v, 1, axis=0)) * cap
    energy = float(np.sum(modes * dq))
    misses = int(np.count_nonzero((samples >= ch.V / 2) != bits))
    signed = np.where(bits > 0, samples / ch.V - 0.70, 0.30 - samples / ch.V)
    rises = np.count_nonzero(bits > np.roll(bits, 1, axis=0))
    return {
        'useful_bits': useful_count, 'wire_bits': bits.size,
        'rise_fraction': rises / bits.size,
        'center_mismatches': misses, 'trace_margin_mV': 1000 * ch.V * signed.min(),
        'source_pJ': energy, 'pJ_offered_bit': energy / useful_count,
        'pJ_verified_bit': energy / useful_count if not misses else None,
    }


def simulate():
    rows, pairs, phases = [], [], []
    traces = list(traffic())
    cache = {}
    for case, group in CASES.items():
        for rate in RATES:
            available = LANES * rate * EFF
            for name, payload, framed in traces:
                paths = {}
                for path, ch in group.items():
                    local = path == 'A'
                    wire_rate = rate * EFF if local else rate
                    key = (ch, wire_rate, local)
                    if key not in cache:
                        response = channel_response(ch, wire_rate)
                        cache[key] = (response[-1], {
                            tag: replay(p if local else f, p.size, ch, response)
                            for tag, p, f in traces
                        })
                    margin, results = cache[key]
                    guard = float(margin[40:61].min())
                    if case == 'nominal' and name == 'random':
                        for phase, m in zip(PHASE, margin):
                            phases.append(dict(path=path, raw_Gbps=rate, phase_UI=phase,
                                               worst_margin_mV=m * ch.V * 1000))
                    row = dict(case=case, traffic=name, raw_Gbps=rate, path=path,
                               wire_Gbps=wire_rate, **vars(ch), **results[name],
                               center_worst_mV=margin[CENTER] * ch.V * 1000,
                               guard_worst_mV=guard * ch.V * 1000,
                               guard_pass=int(guard >= 0))
                    rows.append(row)
                    paths[path] = row
                pair = dict(case=case, traffic=name, raw_Gbps=rate,
                            capacity_Gbps=available, target_duty=TARGET_GBPS / available
                            if available >= TARGET_GBPS else None)
                for path, row in paths.items():
                    pair[path + '_guard_pass'] = row['guard_pass']
                for ref in ['A', 'B']:
                    delta = None
                    e_ref, e_c = paths[ref]['pJ_verified_bit'], paths['C']['pJ_verified_bit']
                    if e_ref is not None and e_c is not None:
                        delta = e_c - e_ref
                    prefix = 'C_minus_' + ref
                    pair[prefix + '_pJ_bit'] = delta
                    pair[prefix + '_target_mW'] = (
                        delta * TARGET_GBPS if delta is not None and available >= TARGET_GBPS
                        else None)
                    pair[prefix + '_full_mW'] = delta * available if delta is not None else None
                net = pair['C_minus_A_target_mW']
                pair['room_for_other_mW'] = BUDGET_MW - net if net is not None else None
                pairs.append(pair)
    return rows, pairs, phases


def write_csv(name, rows):
    with (ROOT / 'data' / name).open('w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v, '.11g') if isinstance(v, float) else v for k, v in row.items()})


def limits():
    """Find guard crossings in the added contact capacitance at nominal R, L and swing."""
    for rate in (0.78125, 1, 1.25, 1.5, 1.75, 2):
        def worst(added):
            ch = fixtures(contact_c=added)['C']
            return channel_response(ch, rate)[-1][40:61].min()

        added = brentq(worst, 0, 8, xtol=1e-6)
        group = fixtures(contact_c=added)
        a, c = group['A'], group['C']
        for name, payload, framed in traffic():
            a_pj = replay(payload, payload.size, a, channel_response(a, EFF * rate))
            c_pj = replay(framed, payload.size, c, channel_response(c, rate))
            net = c_pj['pJ_verified_bit'] - a_pj['pJ_verified_bit']
            yield dict(raw_Gbps=rate, traffic=name, joint_ground_pF_at_guard_zero=added,
                       C_minus_A_pJ_bit=net, room_for_other_mW=BUDGET_MW - net * TARGET_GBPS)


def plot(rows, pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    navy, blue, amber, green = '#172b3e', '#3567a6', '#cb5b19', '#087b70'
    plt.rcParams.update({'font.size': 10, 'text.color': navy, 'axes.labelcolor': navy,
                         'xtick.color': navy, 'ytick.color': navy})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.45))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.78, wspace=0.40)
    fig.suptitle('Eight-lane simulation   /   Signal margin and energy', x=0.038,
                 y=0.975, ha='left', fontsize=16, weight='bold')
    for ax in (left, right):
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
    left.set_title('Worst margin across 0.40–0.60 UI', loc='left', weight='bold', pad=11)
    for case, path, label, color in [('nominal', 'B', 'Fixed', blue),
                                      ('nominal', 'C', 'Joint +1 pF', green),
                                      ('heavy_contact', 'C', 'Joint +3.5 pF', amber)]:
        sel = [r for r in rows if r['case'] == case and r['path'] == path
               and r['traffic'] == 'random' and r['raw_Gbps'] <= 3]
        left.plot([r['raw_Gbps'] for r in sel], [r['guard_worst_mV'] for r in sel],
                  label=label, marker='o', markersize=4.8, color=color, lw=2)
    left.axhline(0, color=navy, lw=1, ls='--')
    left.set(ylim=(-430, 280), xlim=(0.45, 3.05), ylabel='Margin (mV)',
             xlabel='Raw rate per wire (Gb/s)')
    left.grid(axis='y', color='#dae3e9')
    left.legend(frameon=False, loc='lower left', fontsize=9)
    right.set_title('Extra signal power at 5 Gb/s useful', loc='left', weight='bold', pad=11)
    combinations = [('low_swing', 'random', '0.6 V · random'),
                    ('nominal', 'quantized', '0.8 V · 4-bit'),
                    ('nominal', 'random', '0.8 V · random'),
                    ('high_swing', 'random', '1.0 V · random'),
                    ('heavy_contact', 'random', '0.8 V · +3.5 pF')]
    for i, (case, traffic_name, label) in enumerate(combinations):
        r = next(p for p in pairs if p['case'] == case and p['traffic'] == traffic_name
                 and p['raw_Gbps'] == 1)
        total, joint = r['C_minus_A_target_mW'], r['C_minus_B_target_mW']
        right.barh(i, total - joint, height=.50, color=blue, label='Fixed − local' if not i else None)
        right.barh(i, joint, height=.50, left=total - joint, color=amber,
                   label='Joint − fixed' if not i else None)
        right.text(total + .12, i, f'{total:.2f}', va='center', fontsize=9)
    right.set_yticks(range(len(combinations)), labels=[row[2] for row in combinations])
    right.set(xlim=(0, 8.1), ylim=(5.3, -0.9), xlabel='mW per slice at 1 Gb/s per wire')
    right.axvline(BUDGET_MW, color=navy, lw=1, ls='--')
    right.text(BUDGET_MW - .12, -.63, '7.81 mW budget', ha='right', va='center', fontsize=9)
    right.grid(axis='x', color='#dae3e9')
    right.legend(frameon=False, loc='lower left', ncol=2, fontsize=9)
    (ROOT / 'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT / 'figures' / 'slice.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    (ROOT / 'data').mkdir(exist_ok=True)
    rows, pairs, phases = simulate()
    write_csv('slice_payloads.csv', list(payload_rows()))
    write_csv('slice_paths.csv', rows)
    write_csv('slice_pairs.csv', pairs)
    write_csv('slice_phase.csv', phases)
    write_csv('slice_limits.csv', list(limits()))
    plot(rows, pairs)
    for p in pairs:
        if p['case'] == 'nominal' and p['raw_Gbps'] == 1:
            print(p)
