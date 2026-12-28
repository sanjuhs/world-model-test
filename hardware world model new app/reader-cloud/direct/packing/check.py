"""No PDK needed. Match RTL and gate counts and check independent arithmetic."""
from pathlib import Path
import csv
import sys
src=Path(__file__).resolve().parent
def read(name):
    with (src/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
act,timing,power,window,sinks=map(read,['activity','timing','power','window','sinks'])
assert list(map(len,[act,timing,power,window,sinks]))==[6,36,54,72,6]
lines=set(Path(sys.argv[1]).read_text().splitlines())
assert 'PASS,test' in lines
for a in act:
    assert 'PASS,'+','.join(a[k] for k in ['mode','cycles','words','output_flips']) in lines
    live=a['mode']!='quiet'
    assert int(a['clock_rises'])==784
    assert int(a['gates'])==(106)
    assert int(a['result_rises_each'])==96*live and int(a['write_rises_each'])==4*live
    root=32 if a['mode']=='aligned' else 40
    assert int(a['root_rises_each'])==root*live*(a['build']=='tree')
def key(r):
    return r['build'],r['corner'],r['load_fF']
sta={key(r):r for r in timing if r['budget_ns']=='2.5'}
watts={(key(r),r['mode']):r for r in power}
assert len(sta)==9 and len(watts)==54
for r in timing:
    ok=min(float(r['setup_ns']),float(r['hold_ns']))>=0 and r['reported_violations']=='0'
    assert ok==bool(int(r['timing_ok']))
    if r['build']=='tree' and r['budget_ns']=='2.5':
        assert ok and float(r['min_arrival_ns'])>=.2
for r in power:
    assert r['unannotated']=='0' and r['timing_ok']==sta[key(r)]['timing_ok']
    total=float(r['total_mW'])
    assert abs(sum(float(r[k]) for k in ['internal_mW','switching_mW','leak_mW'])-total)<total*3e-6
    idle=float(watts[key(r),'quiet']['total_mW'])
    if r['mode']!='quiet':
        assert abs(float(r['increment_pJ'])*int(r['vectors'])-(total-idle)*6*784)<2e-5
    else:
        assert r['increment_pJ']==''
for a in act:
    # Each vector also toggles busy, out_valid and out_last twice each.
    switches=int(a['output_flips'])+6*(int(a['words'])//24)
    for c,v in [('tt',1.2),('ss',1.08),('ff',1.32)]:
        q,r=[float(watts[(a['build'],c,load),a['mode']]['switching_mW']) for load in ('30','100')]
        expected=.07*v*v*switches/(2*784*6)
        assert abs(r-q-expected)<3e-6,(a['build'],c,a['mode'],r-q,expected)
for row in window:
    if row['max_input_ns']=='2.5':
        assert min(float(row[k]) for k in ['setup_ns','hold_ns','input_setup_ns','input_hold_ns'])>0
for r in sinks:
    assert int(r['pins'])==(78 if r['interface']=='packer_to_hop' else 183)
    assert 0<float(r['peak_fF'])<100
p=read('periods')
assert len(p)==12 and len(read('wiring'))==12 and all(int(r['inside']) for r in read('wiring'))
for r in p:
    period=int(r['period'])
    assert int(r['wait'])+34<=period
    assert int(r['words'])==(0 if r['mode']=='quiet' else 96)
    if r['mode']!='quiet':
        idle=next(float(q['total_mW']) for q in p if q['period']==r['period'] and q['mode']=='quiet')
        assert abs(float(r['increment_pJ'])-(float(r['total_mW'])-idle)*period*6)<1e-5
print('PASS RTL, 6 gate traces, 36 timing and 54 power rows, 72 windows, 12 wiring and 12 issue interval checks')
