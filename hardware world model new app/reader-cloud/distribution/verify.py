"""Offline numerical and protocol checks using saved path data."""
import math
import runpy
from model import HERE, activity, read, results


def same(new, old):
    for a,b in zip(new, old, strict=True):
        assert a.keys()==b.keys()
        for k, x in a.items():
            if isinstance(x,float):
                assert math.isclose(x,float(b[k]),rel_tol=1e-9,abs_tol=1e-10), (k,x,b[k])
            else:
                assert str(x)==b[k], (k,x,b[k])


if __name__=='__main__':
    paths = read('paths.csv')
    assert len({(r['drive'],r['spacing_um'],r['corner'],r['sinks']) for r in paths}) == 27
    for p in paths:
        n = 32//math.isqrt(int(p['sinks']))
        assert int(p['active_mux'])==2*math.log2(n)
        assert int(p['group_mux'])==128*(32**2-int(p['sinks']))
        d = (n-1)*math.sqrt(.0245413386*6/.90)
        assert abs(float(p['path_mm'])-d)<1e-8
        c = d*1e3*(.13139+.19249)/2
        assert abs(float(p['wire_fF'])-c)<1e-6
        assert abs(float(p['wire_pJ_bit'])-.25*c*float(p['V'])**2/1e3)<1e-8
        assert float(p['wire_pJ_bit'])<float(p['switch_pJ_bit'])<float(p['path_pJ_bit'])
        assert abs(float(p['switch_pJ_bit'])+float(p['internal_pJ_bit'])-float(p['path_pJ_bit']))<1e-8
        assert abs(float(p['slack_ns'])+float(p['arrival_ns'])-2)<1e-8
        if p['corner']=='ss':
            assert (float(p['slack_ns'])>0)==(p['drive']=='16' and p['sinks']=='16')
    a = list(activity())
    same(a, read('activity.csv'))
    assert a[0]['rises']==52232 and a[0]['bits']==210432
    cost = read('cost.csv')
    same(results(paths,a[0]), cost)
    assert len(cost)==54
    for r in cost:
        assert 0<float(r['read_Tbps'])<float(r['peak_Tbps'])
        assert int(r['data_contacts'])==32*int(r['groups'])*int(r['sinks'])
        for variant in ('direct','tree'):
            inc = float(r[variant+'_pJ_bit'])*float(r['read_Tbps'])
            assert abs(inc-float(r[variant+'_W']))<1e-8
            if variant=='tree':
                inc += float(r['tree_leak_mW'])*1e-3
            assert abs(float(r['input_'+variant+'_W'])-float(r['base_input_W'])-inc/.9)<1e-8
    exp = runpy.run_path(str(HERE/'stripe.py'))['experiment']
    striped = [exp(s,p) for s in (4,16) for p in (138,163,196)]
    same(striped, read('stripe.csv'))
    for r in striped:
        assert r['bits_per_beat']*r['stripes']==128
        assert r['contacts_per_stripe']*r['stripes']==32
        assert r['read_B_8B_56']==4337077248
        assert r['min_same_bank_ns']==(8 if r['stripes']==4 else 16)
    print('PASS 27 path summaries, 54 cost rows, six activity rows, six striped replays of 21,114 beats')
