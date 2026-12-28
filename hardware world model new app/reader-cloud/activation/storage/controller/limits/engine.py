"""Probe the standalone engine. Run from any directory with THIRD and PDK set."""
import argparse
import csv
import io
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse(text, corner):
    for block in text.split('WINDOW ')[1:]:
        early = .1
        slew, late = map(float, block.splitlines()[0].split())
        timing, rest = block.split('\nTAKE\n')
        take, rest = rest.split('\nPIN_LIMITS\n')
        rules, data = rest.split("DATA\n")
        row = dict(corner=corner, x_slew_ns=slew, x_min_ns=early, x_max_ns=late,
                   pin_violations=rules.count('(VIOLATED)'))
        loads = []
        for kind, name in [('min', 'hold'), ('max', 'setup')]:
            row[name + '_ns'] = float(re.search('worst slack '+kind+r'\s+([-.0-9]+)', timing)[1])
            paths = [p for p in data.split('Startpoint: ')[1:] if 'Path Type: '+kind in p]
            assert len(paths) == len({p.split()[0] for p in paths}) == 32
            slack = []
            for p in paths:
                cap, transition, _, arrival = map(float, next(s for s in p.splitlines()
                                                          if ' (in)' in s).split()[:4])
                assert transition == slew and arrival == (early if kind == 'min' else late)
                loads.append(cap)
                slack.append(float(re.search(r'([-.0-9]+)\s+slack \(', p)[1]))
            row['x_' + name + '_ns'] = min(slack)
            assert row[name + '_ns'] <= min(slack) + 1e-6
            port, = (p for p in take.split('Startpoint: ')[1:] if 'Path Type: '+kind in p)
            transition, _, arrival = map(float, next(s for s in port.splitlines()
                                                     if 'x_take (out)' in s).split()[-6:-3])
            row['take_' + kind + '_ns'] = arrival
            row['take_' + kind + '_path_slew_ns'] = transition
        row.update(x_min_fF=round(1000*min(loads), 3), x_max_fF=round(1000*max(loads), 3))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify without rewriting')
    args = parser.parse_args()
    third = Path(os.environ['THIRD']).resolve()
    pdk = Path(os.environ['PDK']).resolve()
    assert 'period 6.0' in (third / 'stream.sdc').read_text()
    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / 'engine.tcl').write_bytes((HERE / 'engine.tcl').read_bytes())
        for corner in ('tt', 'ss', 'ff'):
            lib, = (pdk / 'liberty').glob('*_'+corner+'_*lib')
            log = subprocess.check_output([os.environ.get('OR_BIN', 'openroad'), '-threads', '1',
                                           '-no_init', '-exit', 'engine.tcl'],
                                          env=dict(os.environ, LIB=str(lib), THIRD=str(third)),
                                          cwd=scratch, text=True)
            rows.extend(parse(log, corner))
    assert len(rows) == 30
    assert all(min(r['setup_ns'], r['hold_ns']) > 0 and not r['pin_violations'] for r in rows)
    for a, b in zip(rows[::2], rows[1::2]):
        assert (a['x_max_ns'], b['x_max_ns']) == (3.0, 3.9)
        assert abs(a['x_setup_ns'] - b['x_setup_ns'] - .9) < .000003
        assert a['x_hold_ns'] == b['x_hold_ns']
        assert all(a[k] == b[k] for k in a if k.startswith('take_'))
    # Compare unchanged handshake timing to the independent 1.5 ns runs.
    original = HERE / '../../../physical/engine/window.csv'
    with original.open() as f:
        old = {r['corner']: r for r in csv.DictReader(f)}
    assert all(r[k] == float(old[r['corner']][k]) for r in rows for k in r if k.startswith('take_'))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    file = HERE / 'engine.csv'
    if args.check:
        assert file.read_text() == output.getvalue()
    else:
        file.write_text(output.getvalue())
    print('Verified 30 engine windows and matched all return-path checks')


if __name__ == '__main__':
    main()
