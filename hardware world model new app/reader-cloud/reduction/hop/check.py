"""Offline arithmetic, clock and load checks against independent RTL runs."""
from collections import Counter
import csv
from pathlib import Path
import sys

src=Path(__file__).resolve().parent
def rows(name):
    with (src/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
activity,timing,power,early=map(rows,['activity','timing','power','early'])
assert [len(r) for r in [activity,timing,power,early]]==[54,57,342,27]
logs=Counter(x.removeprefix('PASS,') for x in Path(sys.argv[1]).read_text().splitlines() if x.startswith('PASS,'))
assert len(logs)==18
for a in activity:
    cols='width mode cycles valid data_flips data_rises tag_flips'.split()
    assert logs[','.join(a[k] for k in cols)]==2
    assert a['clk_rises']=='512' and a['rises_per_icg']==a['valid']
    assert int(a['icg_count'])==((int(a['width'])+27)//16 if a['build']=='split' else 1)
def key(r):
    return r['build'],r['width'],r['corner'],r['load_fF']
sta={key(r):r for r in timing}
p={(key(r),r['mode']):r for r in power}
assert len(sta)==57 and len(p)==342
for r in timing:
    ok=int(min(float(r['setup_ns']),float(r['hold_ns']))>=0 and int(r['reported_violations'])==0)
    assert int(r['timing_ok'])==ok
for r in power:
    assert r['unannotated']=='0'
    assert r['timing_ok']==sta[key(r)]['timing_ok']
    total=float(r['total_mW'])
    summed=sum(float(r[k]) for k in ['internal_mW','switching_mW','leak_mW'])
    assert abs(summed-total)<total*3e-6
    idle=float(p[key(r),'quiet']['total_mW'])
    if int(r['valid']):
        assert abs(float(r['increment_pJ'])*int(r['valid'])-(total-idle)*3072)<1e-5
    else:
        assert r['mode']=='quiet' and not r['increment_pJ']
# Static valid and mismatch in these modes. OpenSTA uses half the transition
# count, including falling edges, as the equivalent charging event count.
for a in activity:
    if a['build']!='split' or a['mode']=='quarter':
        continue
    for c,v in [('tt',1.20),('ss',1.08),('ff',1.32)]:
        k=('split',a['width'],c)
        u,t=[float(p[k+(load,),a['mode']]['switching_mW']) for load in ('100','200')]
        edges=int(a['data_flips'])+int(a['tag_flips'])
        assert abs((t-u)-0.1*v*v*edges/(2*3072))<3e-6
node=[r for r in timing if r['width']=='65' and r['build']=='split' and r['load_fF']=='200']
assert len(node)==3 and all(int(r['timing_ok']) for r in node)
assert min(float(r['min_arrival_ns']) for r in node)>=.20
assert max(float(r['max_arrival_ns']) for r in node)<2
for r in early:
    if r['width']=='65' and float(r['min_input_ns'])==.20:
        assert min(float(r[k]) for k in ('setup_ns','hold_ns','ring_hold_ns'))>0
print('PASS 36 RTL runs, 54 gate activity rows, 57 STA, 342 power, 27 hold stress, load-energy check')
pins,leads=map(rows,['pins','leads'])
assert len(pins)==234 and len(leads)==12
for a in leads:
    peak=max(max(float(p['early_fF']),float(p['late_fF'])) for p in pins if p['corner']==a['corner'])
    assert peak==float(a['peak_sink_fF'])
    assert abs(float(a['max_run_um'])*float(a['fF_per_um']) + peak-int(a['load_fF']))<1e-5
    assert float(a['late_ns'])<=2 and float(a['slew_ns'])<=.60
print('PASS 234 next-hop pin loads, 12 length checks')
