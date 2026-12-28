"""Verify 55 nm endpoint data, duty and payload accounting independently."""
from pathlib import Path
import csv

src=Path(__file__).resolve().parent
def read(name):
    with (src/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
sta,ports,guard,power,audit,faults,pair=map(read,['timing','ports','guard','power','audit','faults','pair'])
assert list(map(len,[sta,ports,guard,power,audit,faults,pair]))==[9,48,72,99,22,20,66]
for r in sta:
    assert float(r['setup_ns'])>0 and float(r['hold_ns'])>0
    assert r['timing_ok']=='1' and r['rule_violations']=='0'
    selected=[p for p in ports if p['phase']=='all' and p['build']==r['build'] and p['corner']==r['corner']]
    assert sum(int(p['pins']) for p in selected)==(129 if r['build']=='tx73' else 132)
for r in guard:
    assert min(float(r[k]) for k in ['setup_ns','hold_ns','input_setup_ns','input_hold_ns'])>0
for r in audit:
    assert int(r['cycles'])==12*int(r['period'])==int(r['tx_rises'])==int(r['rx_rises'])
    assert int(r['starts'])==int(r['commits'])==(0 if r['mode']=='quiet' else 12)
    assert int(r['payload_bits'])==int(r['commits'])*136*128
    assert int(r['checked_words'])==1632+int(r['commits'])*136
for build in ['rx89','rx96']:
    selected=[r for r in faults if r['build']==build]
    assert sum(int(r['cases']) for r in selected)==430
    assert {r['test'] for r in selected if r['bad_commits']!='0'}=={'same_bit','swap'}
    assert sum(int(r['accepted']) for r in selected)==3
def key(r):
    return r['corner'],r['mode'],int(r['period'])
watts={(r['build'],*key(r)):float(r['total_mW']) for r in power}
assert len(watts)==99
for r in power:
    assert r['unannotated']=='0'
    total=float(r['total_mW'])
    assert abs(sum(float(r[k]) for k in ['internal_mW','switching_mW','leakage_mW'])-total)<total*3e-6
    if int(r['payload_bits']):
        idle=watts[r['build'],r['corner'],'quiet',138]
        assert abs((total-idle)*2*int(r['cycles'])/208896-float(r['incremental_pJ_bit']))<1e-9
for r in pair:
    c,m,p=key(r)
    total=sum(watts[b,c,m,p] for b in ['tx73',r['rx']])
    idle=sum(watts[b,c,'quiet',138] for b in ['tx73',r['rx']])
    assert abs(total-float(r['total_mW']))<1e-8
    if m!='quiet':
        rate=136*128/(2*p)
        assert abs(rate-float(r['payload_Gbps']))<1e-7
        assert abs(total/rate-float(r['full_pJ_bit']))<1e-8
        assert abs((total-idle)/rate-float(r['incremental_pJ_bit']))<1e-8
print('PASS 9 STA, 72 guard screens, 22 gate windows, 860 fault cases, 99 power rows and 66 pair totals')
