"""Derive input constraints and read data timing for the 256x128 single-port macro."""
import argparse
from hashlib import sha256
import io
from itertools import product
from pathlib import Path
import re
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from views import ASSETS, CORNERS, check, read_view, extract, values, render

CONFIG = '256x128_m4'
NAME = 'ics55_ecos_sram_' + CONFIG
# Liberty slew indices 0 through 4 are 8, 50, 100, 200 and 400 ps.
SLEW = {50: (1,), 100: (2,), 150: (2, 3)}
LOAD = {20: (1,), 50: (2,)}


def point(table, rows, cols):
    # Requested points are exact knots or midpoints of one or both axes.
    return sum(table[5*i + j] for i, j in product(rows, cols)) / (len(rows)*len(cols))


def arc(pin, condition, kind):
    found = [a for a in pin.split('timing()')[1:]
             if f'when : "{condition}";' in a and f'timing_type : {kind};' in a]
    check(len(found) == 1 and 'related_pin : "CLK";' in found[0], 'clock arc')
    return found[0]


def cap(text):
    return 1000*float(re.search(r'\bcapacitance\s*:\s*([\d.]+)', text)[1])


def tables(lib, ds, corner):
    # Independent ordering check prevents a swapped clock and control slew.
    axes = re.findall(r'variable_[12]\s*:\s*(\w+);', lib)
    check(axes[:4] == ['input_net_transition', 'total_output_net_capacitance',
                       'constrained_pin_transition', 'related_pin_transition'], 'template order')
    indices = re.findall(r'index_[12]\("([^"]+)"\)', lib)
    check(indices[2] == indices[3] == indices[0], 'constraint axes')
    for direction in ('rise', 'fall'):
        for limit, expected in (('lower', 30), ('upper', 70)):
            field = f'slew_{limit}_threshold_pct_{direction}'
            check(float(re.search(field+r'\s*:\s*([.\d]+)', lib)[1]) == expected, field)
    pins = {part.split(')')[0]: part for part in lib.split('pin(')[1:]}
    caps = dict(ceb_fF=cap(pins['CEB']), address_fF=cap(lib.split('bus(A)')[1]),
                clk_fF=cap(pins['CLK']), gweb_fF=cap(pins['GWEB']))
    groups = {'ceb_read': [('CEB', 'GWEB')], 'ceb_write': [('CEB', '!GWEB')],
              'addr': [('A[7:0]', '!CEB')], 'gweb': [('GWEB', '!CEB')],
              'web': [('WEB[127:0]', '!CEB & !GWEB')],
              'data': [(f'D[{bit}]', f'!CEB & !GWEB & !WEB[{bit}]') for bit in range(128)]}
    limits = {}
    for group, ports in groups.items():
        for edge in ('setup', 'hold'):
            paths = [arc(pins[p], cond, edge+'_rising') for p, cond in ports]
            limits[group+'_'+edge+'_ns'] = {
                tuple(values(a, transition+'_constraint', 25))
                for a in paths for transition in ('rise', 'fall')}
    q = [arc(pins[f'Q[{bit}]'], '!CEB & GWEB & !MARE', '"rising_edge"') for bit in range(128)]
    delay = {tuple(values(a, 'cell_'+edge, 25)) for a in q for edge in ('rise', 'fall')}
    slew = {tuple(values(a, edge+'_transition', 25)) for a in q for edge in ('rise', 'fall')}

    def reference(name):
        line = re.search(r'\| ' + name + r'\s*\|([^\n]+)', ds)[1]
        return float(line.split('|')[CORNERS.index(corner)])

    for prefix, stem in [('ceb_read', 'trce'), ('ceb_write', 'twce'), ('addr', 'ta')]:
        for edge in ('setup', 'hold'):
            baseline = max(t[0] for t in limits[prefix+'_'+edge+'_ns'])
            check(abs(baseline-reference(stem+edge[0])) <= .000551, prefix+' '+edge)
    for clk, signal, load in product(SLEW, SLEW, LOAD):
        bounds = {name: max(point(t, SLEW[signal], SLEW[clk]) for t in paths)
                  for name, paths in limits.items()}
        cq = [point(t, SLEW[clk], LOAD[load]) for t in delay]
        tr = [point(t, SLEW[clk], LOAD[load]) for t in slew]
        yield dict(corner=corner, clk_slew_ps=clk, input_slew_ps=signal, q_load_fF=load,
                   **bounds, cq_min_ns=min(cq), cq_max_ns=max(cq), q_slew_min_ns=min(tr),
                   q_slew_max_ns=max(tr), datasheet_trcqx_ns=reference('trcqx'), **caps)


def generate(folder):
    ref = extract(folder, CONFIG)
    blob = (folder / (NAME + '.tar.gz')).read_bytes()
    check(sha256(blob).hexdigest() == ASSETS[CONFIG], 'archive hash')
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as t:
        ds = t.extractfile(f'{NAME}/doc/{NAME}.ds').read().decode()
        order = re.search(r'Power Type\s*\|([^\n]+)', ds)[1].split('|')[:8]
        check(tuple(x.strip().lower() for x in order) == CORNERS, 'column order')
        for corner in CORNERS:
            lib = t.extractfile(f'{NAME}/lib/{NAME}_{corner}.lib').read().decode()
            info = read_view(lib, ref, corner, ds)
            for row in tables(lib, ds, corner):
                check(0 < row['cq_min_ns'] <= row['cq_max_ns'] <= info['clk_q_ns'], 'read timing')
                yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    rows = list(generate(args.archives))
    check(len(rows) == 144, 'scenario count')
    output = HERE / 'limits.csv'
    if args.check:
        check(output.read_text() == render(rows), 'stale limits.csv')
    else:
        output.write_text(render(rows))
    print('Verified 144 input and output timing combinations')
