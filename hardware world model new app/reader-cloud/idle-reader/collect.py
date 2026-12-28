"""Read global-routing STA, VCD, and gate logs. Same units as reduction/phy/drive."""
from collections import Counter
import csv
from pathlib import Path
import re
import sys

src = Path(__file__).resolve().parent
scratch = Path(sys.argv[1])
tables = {k: [] for k in ['timing', 'icg', 'power', 'activity', 'faults']}


def find(s, pat):
    return re.search(pat, s, re.M)[1]


def gate_timing(d, c, count):
    text = (d / f'{c}.icg').read_text()
    assert count == int(find(text, r'^GATES (\d+)'))
    values = {'min': {}, 'max': {}}
    for block in text.split('Endpoint: ')[1:]:
        pin = block.split()[0]
        kind = find(block, r'^Path Type: (\w+)')
        assert pin not in values[kind]
        values[kind][pin] = float(find(block, r' +([-.0-9]+) +slack '))
    assert len(values['min']) == count and values['min'].keys() == values['max'].keys()
    setup = min(values['max'].values())
    hold = min(values['min'].values())
    tables['icg'].append(dict(build=d.name, corner=c, load_fF=100, enables=count,
                              enable_setup_ns=setup, enable_hold_ns=hold))
    return min(setup, hold) >= 0


def timing(d, c, load):
    text, *guard = (d / f'{c}.{load}.sta').read_text().split('GUARD ')
    assert len(guard) == 12
    before, rest = text.split('\nRULES\n')
    rules, ports = rest.split('PORTS\n')
    lines = [r.split() for r in ports.split('CRITICAL\n')[0].splitlines()
             if ' (out)' in r and 'rx_' in r]
    assert len(lines) == 262
    setup, hold = [float(find(before, rf'^worst slack {k} +([-.0-9]+)')) for k in ['max','min']]
    gmin = min(float(v) for a in guard for v in re.findall(r' +([-.0-9]+) +slack ',a))
    errors = rules.count('(VIOLATED)')
    missing = int(find(before, r'^Found (\d+) unannotated drivers'))
    assert len(re.findall(r'^ clkload\d+/Y', before, re.M)) == missing
    ok = int(min(setup, hold, gmin) >= 0 and errors == 0)
    arrivals = [float(x[-4]) for x in lines]
    strict = (d / 'repair.log').read_text()
    tables['timing'].append(dict(build=d.name, corner=c, load_fF=load,
        area_um2=find(before, r'^Design area (\d+) '), rc_unannotated=missing,
        setup_ns=setup, hold_ns=hold, rule_violations=errors, worst_guard_input_ns=gmin,
        min_arrival_ns=min(arrivals), max_arrival_ns=max(arrivals),
        max_slew_ns=max(float(x[-6]) for x in lines), timing_ok=ok,
        fits_920ps=int(ok and max(arrivals)<=.920),
        repair_ss_50_setup_ns=find(strict, r'^worst slack max +([-.0-9]+)') if c=='ss' and load==50 else ''))
    return ok


def power(d, load, ok):
    text = (d / f'tt.{load}.power').read_text()
    for a in text.split('ACTIVITY ')[1:]:
        mode, p = a.splitlines()[0].split('_')
        internal, sw, leak, total = [float(v)*1000 for v in find(a, r'^Total +(.+)').split()[:4]]
        if mode == 'quiet':
            idle = total
        duration_ns = 12 * 2 * int(p)
        bits = 0 if mode == 'quiet' else 208896
        tables['power'].append(dict(build=d.name, corner='tt', load_fF=load, mode=mode, period=p,
            internal_mW=f'{internal:.10g}', switching_mW=f'{sw:.10g}', leakage_mW=f'{leak:.10g}',
            total_mW=f'{total:.10g}', incremental_pJ_bit=f'{(total-idle)*duration_ns/bits:.10g}' if bits else '',
            pins=find(a, r'^vcd +(\d+)'), unannotated=find(a, r'^unannotated +(\d+)'),
            all_corners_ok=int(ok), total_pJ_bit=f'{total*duration_ns/bits:.10g}' if bits else ''))


def replay(d, count, sinks):
    run = scratch / ('run' + d.name)
    with (run / 'audit.csv').open() as f:
        for a in csv.DictReader(f):
            head, body = (run / (a['mode']+'_'+a['period']+'.vcd')).read_bytes().split(b'$enddefinitions $end')
            head = head.split(b'$scope module receiver $end')[1]
            gates = re.findall(rb'^\$var wire 1 (\S+) ECK ', head, re.M)
            clocks = Counter(re.findall(rb'^\$var wire 1 (\S+) CK ', head, re.M))
            gated = sum(clocks[g] for g in gates)
            assert len(gates) == count and gated == sinks
            edges = Counter(re.findall(rb'^1(\S+)$', body.split(b'$end\n',1)[1], re.M))
            rises = {edges[g] for g in gates}
            assert not gates or rises == {137*int(a['commits'])}
            # Independently count sink transitions on all externally loaded bus bits.
            top = head.split(b'$scope')[0]
            def signal(name):
                return re.escape(re.search(rb'^\$var wire \d+ (\S+) '+name+rb' ',top,re.M)[1])
            words = re.findall(rb'^b([01]+) '+signal(b'rx_data')+rb'$',body,re.M)
            values = [int(v,2) for v in words]
            flips = sum((a ^ b).bit_count() for a,b in zip(values,values[1:]))
            for pin in (b'rx_valid',b'rx_start',b'rx_error'):
                flips += len(re.findall(rb'^[01]'+signal(pin)+rb'$',body,re.M))-1
            tables['activity'].append(dict(build=d.name, **a, gates=count, gated_sinks=gated,
                                           rises_per_gate=rises.pop() if gates else '', bridge_flips=flips))
    lines = (run/'faults.log').read_text().splitlines()
    assert 'PASS,faults' in lines
    cases = [r.split(',') for r in lines if r.startswith('FAULT,')]
    for key in sorted({r[1] for r in cases}):
        verdicts = [int(r[-2]) for r in cases if r[1] == key]
        tables['faults'].append(dict(build=d.name, pattern=key, trials=len(verdicts),
                                     accepted=sum(verdicts), rejected=len(verdicts)-sum(verdicts)))


with (src/'cases.csv').open() as f:
    for case in csv.DictReader(f):
        d = scratch / ('h'+case['tag'])
        banks = dict(none=0, both=2, parity=1)[case['kind']]
        group = int(case['group'])
        count = banks*((127+group)//group) if banks else 0
        sample = int(case['power'])
        if sample:
            replay(d, count, 128*banks)
        for load in [50, 100]:
            results = [timing(d, c, load) for c in ['tt','ss','ff']]
            if count and load == 100:
                results.extend(gate_timing(d, c, count) for c in ['tt','ss','ff'])
            if sample:
                power(d, load, all(results))

for name, rows in tables.items():
    with (src / f'{name}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows))
