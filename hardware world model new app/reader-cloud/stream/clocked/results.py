"""Verify gate replays, endpoint timing, VCD annotation and two OpenSTA power methods."""
from pathlib import Path
import re
import sys
from edges import count

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from collect import power_rows, match
from system import save
from vectors import CASES

VARIANTS = ('plain', 'split8', 'split16', 'deep8', 'deep16')


def screen(folder, variant):
    for corner in ('tt','ss','ff'):
        text = (folder/(corner+'.screen')).read_text()
        enables, body = text.split('PULSE\n', 1)
        pulse, late = body.split('ENDPULSE\n')
        gates = int(match(r'^GATES (\d+)', enables))
        def margin(which):
            if not gates:
                return ''
            section = enables.split('ENABLE '+which)[1].split('ENABLE')[0]
            data = re.findall(r'^(\w+)/E .*? +([-0-9.]+) \((?:MET|VIOLATED)\)', section, re.M)
            assert len(set(x for x, _ in data)) == len(data) == gates
            return min(float(v) for _, v in data)
        for block in late.split('LATE ')[1:]:
            timing, limits = block.split('LIMITS')
            violations, tails = limits.split('TAKE')
            take, pins = tails.split('DATA')
            outputs = [line.split() for line in take.splitlines() if 'x_take (out)' in line]
            assert len(outputs) == 2
            early, last = sorted(float(row[2]) for row in outputs)
            slew = max(float(row[0]) for row in outputs)
            results = [float(x) for x in re.findall(r' +([-0-9.]+) \((?:MET|VIOLATED)\)',pins)]
            assert len(results) == 2
            yield dict(variant=variant,corner=corner,icgs=gates,gate_setup_ns=margin('max'),
                       gate_hold_ns=margin('min'),pulse_or_gate_violations=pulse.count('(VIOLATED)'),
                       slew_ps=int(float(timing.splitlines()[0])*1000),x_early_ns=.1,x_late_ns=3.9,
                       x_hold_ns=results[0],x_setup_ns=results[1],take_min_ns=early,
                       take_max_ns=last,take_slew_ns=slew,
                       pin_violations=violations.count('(VIOLATED)'),
                       setup_ns=float(match(r'^worst slack max +([-0-9.]+)',timing)),
                       hold_ns=float(match(r'^worst slack min +([-0-9.]+)',timing)))


def extract(root):
    power, wave, windows, replay, failed = [], [], [], [], []
    for name in VARIANTS:
        base = root/name/'repaired'
        builds = [('plain',base)] if name=='plain' else [(name+'_initial',base),(name,base/'fix')]
        if name=='deep16':
            builds.append(('tap16', base/'fix'/'output'))
        if name!='plain':
            txt=(base/'fix'/'take'/'take.log').read_text()
            before,after=re.findall(r' +([-0-9.]+) [v^] x_take \(out\)',txt)
            failed.append(dict(variant=name,corner='ss',take_before_ns=float(before),
                               take_after_ns=float(after),
                               setup_ns=float(match(r'^worst slack max +([-0-9.]+)',txt)),
                               hold_ns=float(match(r'^worst slack min +([-0-9.]+)',txt))))
        for variant, folder in builds:
            if not variant.endswith('_initial'):
                windows.extend(screen(folder,variant))
            for case in CASES:
                cycles = int(match('^PASS '+case+r' cycles=(\d+)',(folder/(case+'.check')).read_text()))
                replay.append(dict(variant=variant,pattern=case,cycles=cycles,passed=1))
            for mode in ('random','quantized','quiet'):
                wave.append(dict(variant=variant,**count(folder,mode)))
            for method, path in [('default',folder),('vcd_clock',folder/'edges')]:
                batch=list(power_rows(variant,path,500/3))
                idle={r['corner']: r['total_mW'] for r in batch if r['activity']=='quiet'}
                for r in batch:
                    logfile = (path/(r['corner']+'.log')).read_text()
                    missing=int(match(r'^Found (\d+) unannotated drivers',logfile))
                    dyn=(r['total_mW']-idle[r['corner']])/r['offered_GMAC_s'] if r['MACs'] else ''
                    power.append(dict(method=method,rc_missing=missing,increment_pJ_MAC=dyn,**r))
    for out,rows in [('power',power),('edges',wave),('windows',windows),('replays',replay),('setup_only',failed)]:
        save(HERE/(out+'.csv'),rows)
        print(out,len(rows))


if __name__=='__main__':
    extract(Path(sys.argv[1]))
