"""Check SRAM read enable and extra activation input slew points independently."""
import argparse
from hashlib import sha256
from itertools import product
import csv
import io
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

import engine
from limits import (ASSETS, CONFIG, CORNERS, HERE, NAME, SLEW, arc, check,
                    extract, point, read_view, render, values)

INPUTS = {8: (0,), **SLEW, 200: (3,), 300: (3, 4), 400: (4,)}


def enable_rows(folder):
    ref = extract(folder, CONFIG)
    blob = (folder / (NAME + '.tar.gz')).read_bytes()
    check(sha256(blob).hexdigest() == ASSETS[CONFIG], 'archive hash')
    old = list(csv.DictReader((HERE / 'limits.csv').read_text().splitlines()))
    check(len(old) == 144, 'original comparison missing')
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as archive:
        ds = archive.extractfile(f'{NAME}/doc/{NAME}.ds').read().decode()
        for corner in CORNERS:
            lib = archive.extractfile(f'{NAME}/lib/{NAME}_{corner}.lib').read().decode()
            read_view(lib, ref, corner, ds)
            axes = re.findall(r'variable_[12]\s*:\s*(\w+);', lib)
            check(axes[2:4] == ['constrained_pin_transition','related_pin_transition'], 'index order')
            indices = re.findall(r'index_[12]\("([^"]+)"\)', lib)
            check(indices[0] == indices[2] == indices[3], 'slew axes')
            pin = lib.split('pin(CEB)')[1].split('pin(')[0]
            check(float(re.search(r'max_transition\s*:\s*([\d.]+)', pin)[1]) == .4, 'CEB limit')
            row = dict(corner=corner)
            for kind in ('setup', 'hold'):
                section = arc(pin, 'GWEB', kind+'_rising')
                paths = [values(section, t+'_constraint', 25) for t in ('rise','fall')]
                grid = {(pin, clk): [point(data, INPUTS[pin], SLEW[clk]) for data in paths]
                        for pin, clk in product(INPUTS, SLEW)}
                for r in old:
                    if r['corner'] == corner:
                        pair = int(r['input_slew_ps']), int(r['clk_slew_ps'])
                        check(abs(max(grid[pair])-float(r[f'ceb_read_{kind}_ns'])) < 1e-9, 'overlap')
                extrema = [x for both in grid.values() for x in both]
                row[kind+'_min_ns'] = min(extrema)
                row[kind+'_max_ns'] = max(extrema)
                # Interpolate each direction first. Then maximize over directions and clock slew.
                row[kind+'_at229_max_ns'] = max(
                    a + (b-a)*29/200 for clk in SLEW
                    for a,b in zip(grid[200,clk], grid[400,clk]))
            yield row


def engine_rows():
    third = Path(os.environ['THIRD']).resolve()
    pdk = Path(os.environ['PDK']).resolve()
    check('period 6.0' in (third/'stream.sdc').read_text(), 'engine period')
    template = (HERE/'engine.tcl').read_text()
    source, n = re.subn(r'foreach slew \{[^}]+\}', 'foreach slew {0.400 0.500}', template)
    check(n == 1, 'engine template')
    original = list(csv.DictReader((HERE/'engine.csv').read_text().splitlines()))
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'wide.tcl').write_text(source)
        for corner in ('tt', 'ss', 'ff'):
            lib, = (pdk/'liberty').glob('*_'+corner+'_*lib')
            # All X paths enter a delay cell. Confirm both slews are inside its lookup grid.
            text = lib.read_text()
            cell = text.split('  cell (DLY4X2H7R)')[1].split('\n  cell (')[0]
            timing = cell.split('timing (')[1]
            grids = re.findall(r'index_1\s*\("([^"]+)"\)', timing)
            check(len(grids) >= 4, 'delay and transition tables')
            for axis in grids:
                knots = list(map(float, axis.split(',')))
                check(min(knots) <= .400 and max(knots) >= .500, 'input slew extrapolation')
            check(float(re.search(r'max_transition\s*:\s*([\d.]+)', cell)[1]) >= .5, 'input limit')
            log = subprocess.check_output([os.environ.get('OR_BIN', 'openroad'), '-threads', '1',
                                           '-no_init', '-exit', 'wide.tcl'],
                                          env=dict(os.environ, LIB=str(lib), THIRD=str(third)),
                                          cwd=tmp, text=True)
            cells = re.findall(r'x\[\d+\] \(in\)\n.*?\(([^)]+)\)', log)
            check(len(cells) == 4*2*32 and set(cells) == {'DLY4X2H7R'}, 'receiver cell')
            prior = next(r for r in original if r['corner'] == corner)
            for r in engine.parse(log, corner):
                check(all(r[k] == float(prior[k]) for k in prior if k.startswith('take_')), 'return')
                yield r


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--check', action='store_true', help='verify without rewriting')
    parser.add_argument('--memory-only', action='store_true', help='skip routed engine STA')
    args = parser.parse_args()
    results = {'enable.csv': list(enable_rows(args.archives))}
    check(len(results['enable.csv']) == 8, 'corners')
    if not args.memory_only:
        rows = list(engine_rows())
        check(len(rows) == 12, 'STA cases')
        check(all(min(r['setup_ns'], r['hold_ns']) > 0 and r['pin_violations'] == 0
                  for r in rows), 'engine timing')
        results['wide.csv'] = rows
    for filename, records in results.items():
        path = HERE / filename
        if args.check:
            check(path.read_text() == render(records), 'stale ' + filename)
        else:
            path.write_text(render(records))
        print('Verified', filename, len(records), 'rows')
