"""Independent duty, wire-energy and boundary checks."""
import csv
from pathlib import Path

src=Path(__file__).resolve().parent
def read(name):
    with (src/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
sta,ports,power,traces=map(read,['timing','ports','power','activity'])
assert list(map(len,[sta,ports,power,traces]))==[66,264,80,40]
ref='hf16-102-24'
for r in sta:
    ok=int(min(float(r[k]) for k in ('setup_ns','hold_ns','worst_guard_input_ns'))>=0 and int(r['rule_violations'])==0)
    assert int(r['timing_ok'])==ok
    group=[p for p in ports if all(p[k]==r[k] for k in ('build','corner','load_fF'))]
    assert sum(int(p['pins']) for p in group)==131
    assert int(r['fits_920ps'])==int(ok and max(float(p['max_arrival_ns']) for p in group)<=.92)
    if r['build']==ref:
        assert r['fits_920ps']=='1' and float(r['min_arrival_ns'])>=.20
        assert .025<=float(r['min_slew_ns'])<=float(r['max_slew_ns'])<=.25
pwr={(r['build'],r['mode'],r['period'],r['load_fF']):r for r in power}
assert len(pwr)==80
for r in traces:
    b,m,p=r['build'],r['mode'],r['period']
    n=int(r['cycles'])
    assert int(r['rx_rises'])==int(r['tx_rises'])==12*int(p)==n
    assert int(r['commits'])==int(r['starts'])==(0 if m=='quiet' else 12)
    assert int(r['payload_bits'])==int(r['commits'])*136*128
    for load in ['50','100']:
        a=pwr[b,m,p,load]
        assert a['unannotated']=='0'
        assert float(a['total_mW'])>0
        if m!='quiet':
            inc=float(a['total_mW'])-float(pwr[b,'quiet','138',load]['total_mW'])
            assert abs(inc*2*n/208896-float(a['incremental_pJ_bit']))<1e-8
    measured=float(pwr[b,m,p,'100']['switching_mW'])-float(pwr[b,m,p,'50']['switching_mW'])
    predicted=int(r['bridge_flips'])*0.050*1.2**2/(2*n*2)
    assert abs(measured-predicted)<4e-6,(r,measured,predicted)
print('PASS 66 timing screens, 264 port groups, 40 gate traces, 80 power points, load-energy consistency')
