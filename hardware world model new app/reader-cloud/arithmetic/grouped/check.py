"""Offline comparison against the tap16 and fold reference traces."""
from pathlib import Path
import csv

here=Path(__file__).resolve().parent
def read(name,count=None):
    with (here/(name+'.csv')).open() as f:
        rows=list(csv.DictReader(f))
    if count:
        assert len(rows)==count,name
    return rows
def only(rows,**keys):
    r,=[r for r in rows if all(r[k]==v for k,v in keys.items())]
    return r

ref=read('../../stream/clocked/replays')
for r in read('replays',110):
    baseline=only(ref,variant='tap16',pattern=r['pattern'])
    assert r['cycles']==baseline['cycles'] and r['passed']=='1'
fold=read('../../reduction/fold/replays')
for r in read('paired',8):
    baseline=only(fold,build='rtl',mode=r['mode'])
    assert all(r[k]==baseline[k] for k in ('cycles','outputs','fault'))

orig=read('../../stream/clocked/power')
p=read('power',99)
loaded=read('loaded',9)
for table in [p,loaded]:
    for r in table:
        idle=only(table,variant=r['variant'],corner=r['corner'],activity='quiet')
        assert r['method']=='vcd_clock'
        total=float(r['total_mW'])
        if table is p:
            assert int(r['cycles'])==274
            assert int(r['MACs'])==(0 if r['activity']=='quiet' else 8192)
            assert abs(total-sum(float(r[k+'_mW']) for k in ('internal','switching','leakage')))<1e-5
        if r['activity']=='quiet':
            assert not r['increment_pJ_MAC']
        else:
            assert abs((total-float(idle['total_mW']))*1644/8192-float(r['increment_pJ_MAC']))<1e-7
        if r['variant']=='PAIRWIDE':
            assert min(float(r['setup_ns']),float(r['hold_ns']))>0
for m in ['random','quantized']:
    k=dict(method='vcd_clock',activity=m,corner='tt')
    old=float(only(orig,variant='tap16',**k)['increment_pJ_MAC'])
    new=float(only(loaded,variant='PAIRWIDE',**k)['increment_pJ_MAC'])
    assert 0.8<new/old<0.85
    print(m,round(new,5),'incremental pJ/MAC')
for r in read('edges',18):
    assert int(r['max_fanout'])<=16
    assert int(r['all_flop_rises'])==int(r['gated_rises'])+274*(int(r['flops'])-int(r['gated_flops']))
assert sum(int(r['extra_setup']) for r in read('repairs',5))==2
for variant,bad in [('TABLE','hold_ns'),('BOOTH','setup_ns')]:
    assert float(only(p,variant=variant,activity='random',corner='ss')[bad])<0
win=read('windows',90)
assert any(r['variant']=='PAIRBOOTH' and float(r['hold_ns'])<0 for r in win)
for r in win:
    if r['variant']=='PAIRWIDE':
        assert min(float(r['setup_ns']),float(r['hold_ns']))>0
        assert not int(r['pulse_or_gate_violations']) and not int(r['pin_violations'])
b=read('boundary',30)
for variant,late,passes in [('PAIRRADIX','1.5',False),('PAIRWIDE','1.5',True),('PAIRWIDE','1.75',False)]:
    s=only(b,variant=variant,corner='ss',rx_max_ns=late)
    assert (float(s['setup_ns'])>0)==passes
for r in read('ports',36):
    if r['variant']=='PAIRWIDE':
        assert float(r['min_arrival_ns'])>=.1
        assert float(r['max_arrival_ns'])<={'x_take':3.5,'commit':2.6}.get(r['port'],2)
        assert float(r['max_slew_ns'])<={'fault':.60,'out_exp':.25}.get(r['port'],.45)
for r in read('sinks',12):
    assert float(r['peak_sink_fF'])<(200 if r['port']=='rx_error' else 100)
print('PASS grouped timing, power, clock counts, 110 engine and 8 paired replays')
