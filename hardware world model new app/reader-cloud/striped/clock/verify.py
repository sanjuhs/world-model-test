"""Check geometry, clock power, electrical screens and the local gear boundary."""
from math import sqrt, isclose
from choose import read,options,select,save


def check(a,b):
    assert isclose(a,b,abs_tol=1e-7,rel_tol=1e-8), (a,b)


def summary():
    lanes=read('../gear/power.csv')
    def lane(k):
        m,=[r for r in lanes if r['mode']==k and r['build']=='g15' and r['load_fF']=='5'
            and r['period']=='138' and r['corner']=='tt']
        return 32*float(m['total_mW'])
    for row in read('choice.csv'):
        tree=float(row['total_mW'])
        yield dict(sites=row['sites'],tag=row['tag'],period=138,tree_mW=tree,
                   gear_random_mW=lane('random'),gear_quiet_mW=lane('quiet'),
                   total_random_mW=lane('random')+tree,total_quiet_mW=lane('quiet')+tree)


if __name__=='__main__':
    data=read('clock.csv')
    assert len(data)==546
    for r in data:
        f=lambda k:float(r[k])
        v={'tt':1.20,'ff':1.32,'ss':1.08}[r['corner']]
        pitch=sqrt(.0245413386/.9)
        a,b=(f('rows'),f('cols')) if f('rows')<f('cols') else (f('cols'),f('rows'))
        x,y=(.19249,.13139) if f('rows')<f('cols') else (.13139,.19249)
        scale=pitch*(1+f('extra_pct')*.01)*(1.2 if r['tag']=='long' else 1.)
        far=.10 if r['tag']=='short' else .50
        A=(12+32*far)*a*scale
        B=12*b*scale
        check(f('group_mm'),A+B+.001)
        check(f('leg_mm'),((3+far)*a+1.5*b)*scale+.001)
        check(f('wire_pF'),A*x+B*y+.00013139)
        check(f('wire_mW'),f('wire_pF')*v*v*.50)
        check(f('leaf_mW'),32*f('load_fF')*v*v*.0005)
        check(f('total_mW'),f('switching_mW')+f('internal_mW')+f('leakage_mW'))
        assert abs(1-(f('wire_mW')+f('leaf_mW')+f('pin_mW'))/f('switching_mW'))<.003
        check(f('high_ns'),1+f('fall_ns')-f('rise_ns'))
        assert f('valid')==int(f('min_pulse_ns')>=.70 and f('worst_slew_ns')<=.795659 and
                              f('leaf_slew_ns')<=.05 and f('cap_margin_fF')>=0)
    candidates=list(options())
    for name,entries in [('candidates',candidates),('choice',select(candidates,'total_mW')),
                         ('low_skew',select(candidates,'skew_ps'))]:
        for a,b in zip(entries,read(name+'.csv'),strict=True):
            for k,z in a.items():
                if k=='tag':
                    assert z==b[k]
                else:
                    check(z,float(b[k]))
    save('gear_boundary.csv',list(summary()))
    print('PASS 546 clock cases, 91 candidates, 12 power choices and 12 skew choices')
