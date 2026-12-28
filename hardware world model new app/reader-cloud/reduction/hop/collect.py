"""Reduce post-repair reports and verify actual gated-clock VCD edges."""
from collections import Counter
import csv
from pathlib import Path
import re
import sys

src = Path(__file__).resolve().parent
root = Path(sys.argv[1])
tables = dict(activity=[], timing=[], power=[], early=[])
modes = ['quiet','merge','inject','bypass','quarter','small']

def get(text, pattern):
    return re.search(pattern, text, re.M).group(1)

def slacks(text):
    return [float(get(text, rf'^worst slack {k} +([-.0-9]+)')) for k in ['max','min']]

def active(d, build, width, mode):
    text = (d/f'{mode}.check').read_text()
    fields = get(text, r'^PASS,(.+)$').split(',')
    assert fields[:3] == [str(width),mode,'512']
    valid, flips, rises, tags = map(int,fields[3:])
    header, body = (d/f'{mode}.vcd').read_text().split('$enddefinitions')
    clk = get(header, r'^\$var wire 1 (\S+) clk ')
    branches = re.findall(r'^\$var wire 1 (\S+) ECK ', header, re.M)
    assert len(branches) == ((width+27)//16 if build=='split' else 1)
    counts = Counter(body.splitlines())
    stamps = list(map(int, re.findall(r'^#(\d+)$',body,re.M)))
    assert stamps[-1]-stamps[0] == 512*6000
    assert counts['1'+clk] == 512
    assert {counts['1'+b] for b in branches} == {valid}
    tables['activity'].append(dict(build=build,width=width,mode=mode,cycles=512,valid=valid,
      data_flips=flips,data_rises=rises,tag_flips=tags,icg_count=len(branches),
      clk_rises=counts['1'+clk],rises_per_icg=counts['1'+branches[0]]))
    return valid

def measure(d, build, width, corner, load, valid):
    common = dict(build=build,width=width,corner=corner,load_fF=load)
    meta,*activity = (d/f'{corner}.{load}.log').read_text().split('ACTIVITY ')
    before,rest = meta.split('\nRULES\n')
    rules,rest = rest.split('PORTS\n')
    ports,critical = rest.split('CRITICAL\n')
    pins = [r.split() for r in ports.splitlines() if ' (out)' in r]
    assert len(pins)==2*(width+14), (common,len(pins))
    setup,hold = slacks(before)
    violations = rules.count('(VIOLATED)')
    ok = int(min(setup,hold)>=0 and violations==0)
    tables['timing'].append(dict(**common,area_um2=get(meta,r'^Design area (\d+) '),
        rc_unannotated=get(meta,r'^Found (\d+) unannotated drivers'),
        setup_ns=setup,hold_ns=hold,reported_violations=violations,
        min_slew_ns=min(float(r[-6]) for r in pins),max_slew_ns=max(float(r[-6]) for r in pins),
        min_arrival_ns=min(float(r[-4]) for r in pins),max_arrival_ns=max(float(r[-4]) for r in pins),
        timing_ok=ok))
    assert [a.splitlines()[0] for a in activity]==modes
    for a in activity:
        mode=a.splitlines()[0]
        internal,sw,leak,total = [1000*float(p) for p in get(a,r'^Total +(.+)').split()[:4]]
        if mode=='quiet':
            idle=total
        n=valid[mode]
        tables['power'].append(dict(**common,mode=mode,valid=n,
            internal_mW=f'{internal:.10g}',switching_mW=f'{sw:.10g}',leak_mW=f'{leak:.10g}',
            total_mW=f'{total:.10g}', increment_pJ=f'{(total-idle)*3072/n:.10g}' if n else '',
            annotated_pins=get(a,r'^vcd +(\d+)'),unannotated=get(a,r'^unannotated +(\d+)'),
            timing_ok=ok))

def stress(d, width, corner):
    rows=(d/f'{corner}.early').read_text().split('EARLY ')[1:]
    assert len(rows)==3
    for a in rows:
        early=float(a.splitlines()[0])
        setup,hold=slacks(a)
        ring=a.split('Startpoint: ')[-1]
        assert '0.050000' in next(s for s in ring.splitlines() if ' (in)' in s)
        tables['early'].append(dict(width=width,corner=corner,load_fF=200,min_slew_ns=0.05,
           min_input_ns=early,setup_ns=setup,hold_ns=hold,ring_hold_ns=float(get(ring,r' +([-.0-9]+) +slack '))))

for build,prefix in [('base',''),('prefix','p'),('split','s')]:
    for width in (32,64,65):
        d=root/(prefix+str(width))/'repaired'
        valid={m:active(d,build,width,m) for m in modes}
        for corner in (['ss'] if build=='base' else ['tt','ss','ff']):
            for load in ([200] if build=='base' else [100,200,400]):
                measure(d,build,width,corner,load,valid)
            if build=='split':
                stress(d,width,corner)
for name,rows in tables.items():
    with (src/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(name,len(rows))
