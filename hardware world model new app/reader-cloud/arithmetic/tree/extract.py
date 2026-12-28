"""Retain matching timing, functional, activity and energy records without a PDK."""
from pathlib import Path
import re,sys
from counts import count
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'stream'/'clocked'))
from results import screen,power_rows,match,save,CASES

BASE=('h2','h3','h4','fused')
EXTRA=('h2_close','fused_close','final','wide')
POWER=(*BASE,'final','wide')


def location(root,name):
    source='fused' if name in ('final','wide') else name.split('_')[0]
    branch=root/source/'repaired'/'fix'
    if name in EXTRA:
        branch=branch/'close'
    if name=='wide':
        return branch/'final'/'wide'
    return branch/'final' if name=='final' else branch


def outputs(folder,variant):
    for c in ('tt','ss','ff'):
        text=(folder/(c+'.arrival')).read_text()
        pins=[s.split() for s in text.splitlines() if s.endswith(' (out)')]
        assert len(pins)==74
        for name,limit,slew in [('commit',2.6,.45),('out_valid',2,.45),('fault',2,.6),
                                ('out_value',2,.45),('out_exp',2,.25)]:
            bundle=[p for p in pins if p[-2].split('[')[0]==name]
            early=min(float(p[2]) for p in bundle)
            late=max(float(p[2]) for p in bundle)
            transition=max(float(p[0]) for p in bundle)
            yield dict(variant=variant,corner=c,output=name,pins=len(bundle)//2,
                       earliest_ns=early,latest_ns=late,max_slew_ns=transition,
                       max_arrival_limit_ns=limit,max_slew_limit_ns=slew,
                       within_fold_window=int(early>=.1 and late<=limit and transition<=slew))


def chain(folder,variant):
    for c in ('tt','ss','ff'):
        header,*sections=(folder/(c+'.chain')).read_text().split('COST ')
        missing=int(match(r'^Found (\d+) unannotated drivers',header))
        assert len(re.findall(r'^ clkload\d+/Y$',header,re.M))==missing-1
        assert header.count(' wire7/Y')==1
        assert (folder/'gates.v').read_text().count('(net7)')==1
        for block in sections:
            main,detail=block.split('LIMIT')
            setup=float(match(r'^worst slack max +([-0-9.]+)',main))
            hold=float(match(r'^worst slack min +([-0-9.]+)',main))
            errors=main.count('(VIOLATED)')
            take=[line.split() for line in detail.split('TAKE')[1].splitlines() if 'x_take (out)' in line]
            assert len(take)==2
            latest=max(float(x[2]) for x in take)
            yield dict(variant=variant,corner=c,rx_earliest_ns=.10,rx_latest_ns=float(main.splitlines()[0]),
                       min_rx_slew_ps=25,max_rx_slew_ps=500,x_latest_ns=3.90,
                       min_x_slew_ps=25,max_x_slew_ps=300,setup_ns=setup,hold_ns=hold,
                       violations=errors,take_latest_ns=latest,missing_rc=missing,
                       passed=int(min(setup,hold)>=0 and not errors and latest<=3.5))


def load_table(folder):
    for c in ('tt','ss','ff'):
        by_name={}
        for line in (folder/(c+'.pins')).read_text().splitlines():
            if line.endswith(' (in)'):
                pin=line.split()[-2]
                by_name.setdefault(pin,[]).append(float(line.split()[0])*1000)
        assert len(by_name)==131
        for group in ('rx_data','rx_error','rx_valid','rx_start'):
            count=9 if group=='rx_error' else 3
            limit=200 if count==9 else 100
            pins=[max(v) for k,v in by_name.items() if k.startswith(group)]
            yield dict(variant='wide',corner=c,signal=group,pins=len(pins),copies=count,
                       largest_sink_fF=count*max(pins),budget_fF=limit,
                       remaining_fF=limit-count*max(pins))


def collect(root):
    replays,edges,windows,power,summary,basis=[],[],[],[],[],[]
    for name in (*BASE,*EXTRA):
        folder=location(root,name)
        sweep=list(screen(folder,name))
        windows.extend(sweep)
        check=folder/'gates.v'
        netlist=check.read_text()
        assert ('take_driver (.A(take_internal)' in netlist)==(name in EXTRA)
        gates=len(re.findall(r'^ ICG\w+ ',netlist,re.M))
        assert all(gates==r['icgs'] for r in sweep)
        setup=min(r['setup_ns'] for r in sweep)
        hold=min(r['hold_ns'] for r in sweep)
        enables=min(min(r['gate_setup_ns'],r['gate_hold_ns']) for r in sweep)
        errors=sum(r['pin_violations']+r['pulse_or_gate_violations'] for r in sweep)
        latest=max(r['take_max_ns'] for r in sweep)
        passed=min(setup,hold,enables)>=0 and latest<=3.5 and not errors
        fa=len(re.findall('^ ADDFX',netlist,re.M))
        ha=len(re.findall('^ ADDHX',netlist,re.M))
        dff=len(re.findall('^ DFFQ',netlist,re.M))
        assert (fa,ha)==(832,96)
        item=dict(variant=name,full_adders=fa,half_adders=ha,registers=dff,gates=gates,
                  setup_ns=setup,hold_ns=hold,gate_margin_ns=enables,violations=errors,
                  latest_take_ns=latest,interface_ok=int(passed),functional_gate_replays=0,
                  area_um2='',tt_random_mW='',tt_quantized_mW='',tt_quiet_mW='',
                  random_pJ_per_MAC_above_idle='',quantized_pJ_per_MAC_above_idle='')
        summary.append(item)
        if name not in POWER:
            continue
        if name in BASE:
            n=int(match('^PASS independent dots=([0-9]+)',(root/name/'basis.txt').read_text()))
            basis.append(dict(variant=name,single_lane=16384,extremes=4,random=8192,checks=n))
            assert n==24580
        for case in CASES:
            for phase in (('rtl','gate') if name in BASE else ('gate',)):
                f=(root/name/(case+'.rtl')) if phase=='rtl' else folder/(case+'.check')
                n=int(match('^PASS '+case+r' cycles=(\d+)',f.read_text()))
                replays.append(dict(variant=name,simulation=phase,pattern=case,cycles=n,passed=1))
                if phase=='gate':
                    item['functional_gate_replays']+=1
        for mode in ('random','quantized','quiet'):
            stats=count(folder,mode)
            assert stats['gates']==gates and stats['flops']==dff
            edges.append(dict(variant=name,**stats))
        for method,path in [('default',folder),('vcd_clock',folder/'edges')]:
            batch=list(power_rows(name,path,500/3))
            idle={r['corner']:r['total_mW'] for r in batch if r['activity']=='quiet'}
            for r in batch:
                text=(path/(r['corner']+'.log')).read_text()
                missing=int(match(r'^Found (\d+) unannotated drivers',text))
                assert 'Found 0 partially unannotated drivers' in text
                dyn=(r['total_mW']-idle[r['corner']])/r['offered_GMAC_s'] if r['MACs'] else ''
                power.append(dict(method=method,rc_missing=missing,increment_pJ_MAC=dyn,
                                  interface_ok=int(passed),**r))
                if method=='vcd_clock' and r['corner']=='tt':
                    item['area_um2']=r['area_um2']
                    item[f"tt_{r['activity']}_mW"]=r['total_mW']
                    if r['MACs']:
                        item[r['activity']+'_pJ_per_MAC_above_idle']=dyn
    for name,data in [('summary',summary),('windows',windows),('power',power),('edges',edges),
                      ('replays',replays),('basis',basis),('arrival',[r for v in ('final','wide') for r in outputs(location(root,v),v)]),
                      ('loads',list(load_table(location(root,'wide')))),
                      ('chain',[r for v in ('final','wide') for r in chain(location(root,v),v)])]:
        save(HERE/(name+'.csv'),data)
        print(name,len(data))


if __name__=='__main__':
    collect(Path(sys.argv[1]))
