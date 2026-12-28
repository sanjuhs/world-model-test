"""Offline arithmetic, slew and gate replay checks. No PDK needed."""
import csv
from pathlib import Path
src=Path(__file__).resolve().parent

def read(name):
    with (src/(name+'.csv')).open() as stream:
        return list(csv.DictReader(stream))
def key(r):
    return r['build'],r['corner'],int(r['load_fF'])
act,sta,pwr,sink=map(read,['activity','timing','power','receiver'])
assert list(map(len,[act,sta,pwr,sink]))==[6,30,90,9]
oper={(key(r),r['activity']):r for r in pwr}
tim={key(r):r for r in sta}
assert len(oper)==90 and len(tim)==30
for a in act:
    if a['build']=='driver':
        assert a['test_cases']=='19'
    transitions=int(a['data_flips'])+int(a['valid_flips'])
    for corner,vdd in [('tt',1.2),('ss',1.08),('ff',1.32)]:
        m=a['activity']
        base=oper[(a['build'],corner,5),m]
        for load in [5,60,100,150,200]:
            k=a['build'],corner,load
            r=oper[k,m]
            assert r['unannotated']=='0' and r['timing_ok']==tim[k]['timing_ok']
            total=float(r['total_mW'])
            assert abs(total-sum(float(r[n]) for n in ['internal_mW','switching_mW','leakage_mW']))<3e-6*total
            if m!='quiet':
                inc=total-float(oper[k,'quiet']['total_mW'])
                assert abs(inc*274*6/128-float(r['incremental_pJ_input']))<1e-6
                assert abs(inc*274*6/8192-float(r['incremental_pJ_MAC']))<1e-7
            expected=transitions*(load-5)*1e-3*vdd*vdd/(2*274*6)
            delta=float(r['switching_mW'])-float(base['switching_mW'])
            assert abs(delta-expected)<3e-6,(k,m,delta,expected)
for r in read('../fold/power'):
    if (r['variant'],r['profile'],r['method'])==('split16','window','vcd_clock'):
        orig=float(r['total_mW'])
        repeat=float(oper[('base',r['corner'],5),r['activity']]['total_mW'])
        assert abs(orig-repeat)<3e-6
for r in sta:
    ok=int(float(r['setup_ns'])>=0 and float(r['hold_ns'])>=0 and int(r['rule_violations'])==0)
    assert ok==int(r['timing_ok'])
    if r['build']=='driver' and int(r['load_fF'])>=60:
        assert ok and .20<=float(r['min_arrival_ns'])<=float(r['max_arrival_ns'])<=2.50
        assert .025<=float(r['min_slew_ns'])<=float(r['max_slew_ns'])<=.60
for r in sink:
    assert min(float(r[k]) for k in ['setup_ns','hold_ns','input_setup_ns','input_hold_ns'])>=0
print('PASS 30 STA, 90 power, 6 gate traces, 9 receiver checks, baseline match, external-load switching')
