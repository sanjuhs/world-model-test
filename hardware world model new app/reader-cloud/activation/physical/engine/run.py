"""Probe the standalone engine. Run from any directory with THIRD and PDK set."""
import csv
import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse(text, corner):
    for block in text.split('WINDOW ')[1:]:
        slew, early = map(float, block.splitlines()[0].split())
        timing, rest = block.split('\nTAKE\n')
        take, data = rest.split('\nDATA\n')
        row = dict(corner=corner, x_slew_ns=slew, x_min_ns=early, x_max_ns=1.5)
        loads = []
        for kind, name in [('min', 'hold'), ('max', 'setup')]:
            row[name + '_ns'] = float(re.search('worst slack '+kind+r'\s+([-.0-9]+)', timing)[1])
            paths = [p for p in data.split('Startpoint: ')[1:] if 'Path Type: '+kind in p]
            assert len(paths) == len({p.split()[0] for p in paths}) == 32
            slack = []
            for p in paths:
                cap, transition, _, arrival = map(float, next(s for s in p.splitlines()
                                                          if ' (in)' in s).split()[:4])
                assert transition == slew and arrival == (early if kind == 'min' else 1.5)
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
    third = Path(os.environ['THIRD']).resolve()
    pdk = Path(os.environ['PDK']).resolve()
    assert 'period 6.0' in (third / 'stream.sdc').read_text()
    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / 'window.tcl').write_bytes((HERE / 'window.tcl').read_bytes())
        for corner in ('tt', 'ss', 'ff'):
            lib, = (pdk / 'liberty').glob('*_'+corner+'_*lib')
            log = subprocess.check_output([os.environ.get('OR_BIN', 'openroad'), '-threads', '1',
                                           '-no_init', '-exit', 'window.tcl'],
                                          env=dict(os.environ, LIB=str(lib), THIRD=str(third)),
                                          cwd=scratch, text=True)
            rows.extend(parse(log, corner))
    assert len(rows) == 18
    assert all(min(r['setup_ns'], r['hold_ns']) > 0 for r in rows if r['x_min_ns'] == .1)
    assert any(r['corner'] == 'ss' and r['x_hold_ns'] < 0 for r in rows)
    with (HERE / 'window.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
