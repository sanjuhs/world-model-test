"""Extract default, enabled 55 nm SRAM tables from the three pinned releases."""
import argparse
from hashlib import sha256
import io
from pathlib import Path
import re
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'reader-optimization' / 'buffer'))
from buffer import ASSETS, check, extract, render

CORNERS = ('tt1p2v25cctyp', 'tt1p2v85cctyp', 'ff1p32vm40ccmin', 'ff1p32v0ccmin',
           'ff1p32v125ccmin', 'ss1p08vm40ccmax', 'ss1p08v0ccmax', 'ss1p08v125ccmax')


def values(section, name, n):
    group = re.search(r'\b' + name + r'\([^)]*\)\s*\{\s*values\(([^)]*)\)', section)[1]
    data = [float(x) for x in re.findall(r'-?\d+\.?\d*', group)]
    check(len(data) == n, name)
    return data


def read_view(lib, ref, corner, datasheet):
    v = float(corner.split('v')[0][2:].replace('p', '.'))
    temp = int(corner.split('v')[1].split('cc')[0].replace('m', '-'))
    for key, want in [('time_unit', '"1ns"'), ('voltage_unit', '"1V"'),
                      ('current_unit', '"1mA"'), ('leakage_power_unit', '"1pW"'),
                      ('nom_temperature', str(temp)), ('nom_voltage', str(v))]:
        check(re.search(r'\b' + key + r'\s*:\s*(\S+?)\s*;', lib)[1] == want, key)
    check("capacitive_load_unit(1.0,pf)" in lib, "load unit")
    axes = re.findall(r'index_[12]\("([^"]+)"\)', lib)[:2]
    check(axes == ['0.008, 0.05, 0.1, 0.2, 0.4', '0.005, 0.02, 0.05, 0.1, 0.3'], 'grid')
    area = float(re.search(r'\barea\s*:\s*([\d.]+)', lib)[1])
    check(area == ref['macro_um2'], 'inconsistent LEF area')
    leaks = dict(re.findall(r'when : "(!?CEB)";\s*value : ([.\d]+);', lib))
    enabled, standby = (float(leaks[k])/1e6 for k in ('!CEB', 'CEB'))
    row = dict(macro=ref['macro'], corner=corner, macro_um2=area, enabled_uW=enabled)

    def compare(field, number):
        line = re.search(r'\| ' + field + r'\s*\|([^\n]+)', datasheet)[1]
        table = float(line.split('|')[CORNERS.index(corner)])
        check(abs(table-number) <= .000551, f'{corner} {field} {number} vs {table}')

    compare('DC Leakage', enabled/v)
    compare('Standby Leakage', standby/v)
    clk = lib.split('pin(CLK)')[1]
    for op, signal in [('read', 'GWEB'), ('write', '!GWEB')]:
        timing, energy = clk.split(f'when : "!MARE & !CEB & {signal}";')[1:]
        check('timing_type : minimum_period' in timing.split('}')[0], 'period')
        periods = values(timing, 'rise_constraint', 5) + values(timing, 'fall_constraint', 5)
        rise = values(energy, 'rise_power', 5)
        check(len(set(rise)) == 1 and not any(values(energy, 'fall_power', 5)), 'event')
        compare(op.title()+' Current', rise[0]/v)
        compare('trc' if op == 'read' else 'twc', periods[0])
        row[op+'_pJ'] = rise[0]
        row[op+'_period_ns'] = max(periods)
    arcs = lib.split('bus(Q)')[1].split('when : "!CEB & GWEB & !MARE";')[1:]
    check(len(arcs) == int(ref['macro'].split('x')[1]), 'output count')
    delays = []
    for arc in arcs:
        section = arc.split('timing()')[0]
        check('timing_type : "rising_edge"' in section, 'clock edge')
        delays.append(values(section, 'cell_rise', 25) + values(section, 'cell_fall', 25))
    compare('trcq', max(max(x[0], x[25]) for x in delays))
    row.update(clk_q_ns=max(map(max, delays)), standby_uW=standby)
    return row


def views(folder, config):
    ref = extract(folder, config)
    name = 'ics55_ecos_sram_' + config
    archive = (folder / (name + '.tar.gz')).read_bytes()
    check(sha256(archive).hexdigest() == ASSETS[config], 'unexpected archive')
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as t:
        ds = t.extractfile(f'{name}/doc/{name}.ds').read().decode()
        header = re.search(r'Power Type\s*\|([^\n]+)', ds)[1]
        check(tuple(x.strip().lower() for x in header.split('|')[:8]) == CORNERS, 'order')
        for corner in CORNERS:
            lib = t.extractfile(f'{name}/lib/{name}_{corner}.lib').read().decode()
            row = read_view(lib, ref, corner, ds)
            if corner == CORNERS[0]:
                check(all(row[k] == val for k, val in ref.items()), 'TT comparison')
            yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    rows = [row for config in ASSETS for row in views(args.archives, config)]
    order = 'macro corner macro_um2 enabled_uW read_pJ write_pJ read_period_ns write_period_ns clk_q_ns standby_uW'.split()
    result = render([{k: r[k] for k in order} for r in rows])
    output = HERE / 'views.csv'
    if args.check:
        check(output.read_text() == result, 'stale ' + output.name)
    else:
        output.write_text(result)
    print('Verified 3 SRAM macros at 8 corners each')
