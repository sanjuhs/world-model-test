"""Validate archived numeric tables without a PDK or OpenROAD."""
import csv
from math import isclose, sqrt
from stress import stress
from choose import HERE, options


def load(stem):
    with (HERE/(stem+'.csv')).open() as f:
        return list(csv.DictReader(f))


def expect(a,b):
    assert isclose(a,b,rel_tol=1e-8,abs_tol=1e-8), (a,b)


def same(observed, recorded):
    for a,b in zip(observed,recorded,strict=True):
        assert a.keys()==b.keys()
        for k,x in a.items():
            if isinstance(x,float):
                expect(x,float(b[k]))
            else:
                assert str(x)==b[k]


def validate(name,suffix,terminal,factor):
    count = 0
    for p in load(name):
        count += 1
        n = int(p['sites'])
        assert n == int(p['rows'])*int(p['cols'])
        assert int(p['muxes']) == 64*(n-1)
        assert int(p['buffers']) >= 64*n
        v = {'tt':1.2,'ss':1.08,'ff':1.32}[p['corner']]
        f = lambda k: float(p[k])
        assert f('terminal_fF')==terminal and f('wire_factor')==factor
        pitch = sqrt(.0245413386/.9)*1e3
        x = (f('cols')-1)*pitch/2
        y = (f('rows')-1)*pitch/2
        if p['location']=='outer':
            y+=1
        if p['location']=='middle':
            y+=1-pitch
        expect(f('path_mm'), factor*(x+y)*1e-3)
        expect(f('wire_fF'), factor*(.13139*x+.19249*y))
        expect(f('wire_pJ_bit'), .25*v*v*f('wire_fF')*1e-3)
        expect(f('q_pJ_bit'), .25*v*v*.005)
        assert f('switch_pJ_bit')>f('wire_pJ_bit')+.25*v*v*terminal*1e-3
        expect(f('pJ_bit'), f('switch_pJ_bit')+f('internal_pJ_bit')+f('q_pJ_bit'))
        expect(f('total_ns'),f('Q_ns')+f('arrival_ns'))
        expect(f('slack_ns'),31-f('total_ns'))
        expect(f('slew_margin_ns'),.795659-f('max_slew_ns'))
        assert f('passes') == int(min(f('cap_margin_fF'),f('slack_ns'),f('slew_margin_ns'))>=0)
    assert count==390
    for key,sample in options(name):
        stem = 'candidates' if key=='base' else key
        same(sample,load(stem+suffix))
        if key!='base':
            assert [w['sites'] for w in sample]==[128,192,256,1024]
            assert all(w['valid']==1 and w['min_slack_ns']>2 for w in sample)
    return count


if __name__=='__main__':
    n = sum(validate(*case) for case in [('paths','',5,1), ('paths10','10',10,1), ('detour','_detour',10,1.2)])
    cases = list(stress())
    same(cases,load('stress'))
    assert len(cases)==24
    for r in cases:
        assert r['offset_slack_ns']>0
        if r['policy']=='choice':
            assert (r['valid']==0)==(r['wire_factor']>1)
    print(f'PASS {n} OpenSTA path summaries and {len(cases)} fixed-design combinations')
