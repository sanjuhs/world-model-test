"""Charge the external storage clock network in addition to local clock-tree power."""
import numpy as np
from budget_strip import HERE,ETA,pick,scalar,rows,save,ref,plan,scenario,fast,slow

def charge(d,kind,stop,select='choice',wiring='nominal'):
    """fast.csv gate activity already parks TX during draft and attention.
    Correct it to the identical duty as the external clock before adding the tree.
    """
    key=ref(d)
    m,g,p=key.values()
    grid=int(d['grid_sites'])
    tree=pick(HERE/'clock'/(select+'.csv'),sites=grid,tag=wiring)
    gear=pick(HERE/'gear/power.csv',build='g15',corner='tt',load_fF=5,mode='quiet',period=138)
    assert tree['valid']=='1'
    old_policy=d['policy']
    idle,leak=scalar(gear),scalar(gear,'leakage_mW')
    billed=scalar(d,'gear_idle_mW')
    elapsed_fraction=(billed*ETA/g/32-leak)/(idle-leak)
    assert -.00001<=elapsed_fraction<=1.00001
    assert stop in ('always','gaps','burst')
    assert (stop=='burst')==(old_policy in ('burst','park'))
    assert stop!='gaps' or kind=='fast'
    # Always uses a nonstopping external tree and clocks the local gearbox
    # throughout. Stopped rows synchronize the two duties in the existing ledger.
    enabled=1. if stop=='always' else elapsed_fraction
    fix=(enabled-elapsed_fraction)*(idle-leak)*g*32/ETA
    extra=g*(enabled*scalar(tree)+(1-enabled)*scalar(tree,'leakage_mW'))/ETA
    base=scalar(d,'input_W')
    total=base+(fix+extra)*.001
    rate=scalar(d,'tps' if kind=='fast' else 'paced_tps')
    net=rate/1000
    return dict(**key,case=kind,mode=d['mode'],scheme=select,wiring=wiring,clock=stop,policy=old_policy,
        topology=d['topology'],source=d.get('source','none'),phase=d['phase'],grid=grid,
        grid_pct=d['grid_pct'],groups_running=enabled*g,duty=enabled,
        group_clock_mW=tree['total_mW'],skew_ps=tree['skew_ps'],insertion_SS_ns=tree['ss_rise_ns'],
        tps=rate,p05=d.get('p05',''),timely100=d.get('timely100',''),timely150=d.get('timely150',''),
        hits10=d.get('hits',''),before_W=base,local_correction_mW=fix,
        clock_mW=extra,input_W=total,mJ_token=total/net,headroom_mW=1000*(1-total),
        ideal_free_clock_W=base+fix*.001,zero_clock_and_data_route_W=base+.001*(fix-
          scalar(d,'route_mW')-scalar(d,'tree_idle_mW')))

def table():
    for file in ('fast','single','stress'):
        for x in rows(HERE/(file+'.csv')):
            if x['topology']!='reserve10':continue
            if file=='single' and x['overlap']!='0':continue
            if file=='stress' and x['source']=='assumption85' and x['policy']=='on' and x['phase']=='0.6':continue
            kind='single' if file=='single' else 'fast'
            if x['policy'] in ('burst','park'):phases=['burst']
            elif kind=='single':phases=['always']
            else:phases=['always','gaps']
            for stop in phases:
                yield charge(x,kind,stop)
                if file!='stress':
                    yield charge(x,kind,stop,'low_skew')
                    yield charge(x,kind,stop,wiring='long')

if __name__=='__main__':save(HERE/'clocked.csv',list(table()))
