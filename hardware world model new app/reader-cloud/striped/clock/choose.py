"""Lowest typical energy that meets the named electrical screens."""
from pathlib import Path
import csv
from collections import defaultdict

HERE=Path(__file__).resolve().parent

def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def save(name,entries):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=entries[0],lineterminator='\n')
        w.writeheader()
        for row in entries:
            w.writerow({k:format(v,'.11g') if isinstance(v,float) else v for k,v in row.items()})


def options():
    grouped=defaultdict(dict)
    for r in read('clock.csv'):
        k=(int(r['sites']),r['tag'],int(r['drive']),int(r['spacing_um']))
        grouped[k][r['corner'],int(r['extra_pct'])]=r
    for (sites,tag,drive,h),records in grouped.items():
        assert len(records)==6
        t=records['tt',0]
        def span(k):return [float(a[k]) for a in records.values()]
        def mismatch(c):
            return 1000*max(abs(float(records[c,0][k])-float(records[c,2][k])) for k in ('rise_ns','fall_ns'))
        yield dict(sites=sites,tag=tag,drive=drive,spacing_um=h,total_mW=float(t['total_mW']),
                   leakage_mW=float(t['leakage_mW']),wire_mW=float(t['wire_mW']),
                   tt_rise_ns=float(t['rise_ns']),ss_rise_ns=float(records['ss',0]['rise_ns']),
                   worst_slew_ns=max(span('worst_slew_ns')),skew_ps=max(map(mismatch,['tt','ss','ff'])),
                   valid=int(min(span('valid'))),group_mm=float(t['group_mm']),leg_mm=float(t['leg_mm']),
                   cells=int(t['cells']),tt_skew_ps=mismatch('tt'),leaf_slew_ns=max(span('leaf_slew_ns')),
                   min_pulse_ns=min(span('min_pulse_ns')),min_cap_fF=min(span('cap_margin_fF')),
                   switching_mW=float(t['switching_mW']),internal_mW=float(t['internal_mW']),
                   leaf_mW=float(t['leaf_mW']),pJ_raw_bit=float(t['total_mW'])/64)


def select(data,field):
    sets=defaultdict(list)
    for r in data:
        if r['valid']:
            sets[r['sites'],r['tag']].append(r)
    assert len(sets)==12
    return [min(values,key=lambda q:q[field]) for values in sets.values()]


if __name__=='__main__':
    rows=list(options())
    save('candidates.csv',rows)
    save('choice.csv',select(rows,'total_mW'))
    save('low_skew.csv',select(rows,'skew_ps'))
