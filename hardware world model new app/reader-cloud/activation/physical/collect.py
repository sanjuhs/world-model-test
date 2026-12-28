"""Compress measured activity and OpenROAD estimates into portable result tables."""
import itertools
import re
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from system import save,pick

def grab(pattern,s):
    return re.search(pattern,s,re.M)[1]

def port(block):
    return float(grab(r'^\s+([.0-9]+)\s+data arrival time',block))

def parse(work):
    timing=[]
    power=[]
    for kind in ('initial','repaired'):
        root=work if kind=='initial' else work/'repaired'
        assert (root/'gate.csv').read_bytes()==(HERE.parent/'results.csv').read_bytes()
        for mode in ('quiet','random','quantized'):
            stamps=re.findall(r'^#(\d+)$',(root/(mode+'.vcd')).read_text(),re.M)
            assert int(stamps[-1])-int(stamps[0])==548*6000
            count=0 if mode=='quiet' else 512
            assert f'METER {mode} cycles=548 reads={count}' in (root/(mode+'.meter')).read_text()
        for c,(load,late) in itertools.product(['tt','ss','ff'],[(2,.5),(5,.5),(8,.5),(15,.5),(8,1.1)]):
            text=(root/f'{c}.{load}.{late}.log').read_text()
            meta, *reports=text.split('ACTIVITY ')
            first,paths=meta.split('\nSLEW\n')
            setup=float(grab('worst slack max +([-0-9.]+)',first))
            hold=float(grab('worst slack min +([-0-9.]+)',first))
            violations=first.count('(VIOLATED)')
            all_x,rest=paths.split('\nEARLY\n')
            early,last=rest.split('\nDATA\n')
            data,req=last.split('\nREQUEST\n')
            pins=[x.split() for x in all_x.splitlines() if '(out)' in x]
            assert len(set(z[-2] for z in pins))==len(pins)==288
            slew=max(float(z[0]) for z in pins)
            fits=int(min(setup,hold)>=0 and violations==0 and slew<=.20)
            key=dict(build=kind,corner=c,load_fF=load,data_latest_ns=late)
            timing.append(dict(**key,area_um2=int(grab('Design area (\\d+)',first)),
                setup_ns=setup,hold_ns=hold,pin_violations=violations,
                rc_missing=int(grab('Found (\\d+) unannotated drivers',first)),
                x_early_ns=port(early),x_late_ns=port(all_x),max_path_slew_ns=slew,
                data_to_x_arrival_ns=port(data),take_to_request_arrival_ns=port(req),screen=fits))
            if late!=.5: continue
            readings={}
            for block in reports:
                tag=block.splitlines()[0]
                assert int(grab('^unannotated +(\\d+)',block))==0
                def watts(name):
                    return [float(x)*1e3 for x in grab('^'+name+' +(.+)',block).split()[:4]]
                i,s,l,w=watts('Total')
                assert abs(i+s+l-w)<1e-5
                readings[tag]=dict(**key,screen=fits,pattern=tag,pins=int(grab('^vcd +(\\d+)',block)),
                    cycles=548,reads=0 if tag=='quiet' else 512,
                    internal_mW=i,switch_mW=s,leak_mW=l,clock_mW=watts('Clock')[3],total_mW=w)
            assert set(readings)=={'quiet','random','quantized'}
            idle=readings['quiet']['total_mW']
            for r in readings.values():
                bits=r['reads']*96
                inc=(r['total_mW']-idle)*548*6/bits if bits else ''
                power.append(dict(**r,incremental_pJ_read_bit=inc))
    return timing,power

def budget(records):
    for item in records:
        if item['build']!='repaired' or item['pattern']!='random' or item['corner']!='tt':continue
        idle=next(q['total_mW'] for q in records if q['build']=='repaired' and q['pattern']=='quiet'
                  and q['corner']=='tt' and q['load_fF']==item['load_fF'])
        for groups in [48,52,64,96]:
            a=pick('activation/price.csv',groups=groups,delivery='shared',sync='serial',write_pJ=.1,read_pJ=0)
            calls=float(pick('draft.csv',groups=groups,start=2048,policy='serial',p=.85,draft_M=100)['passes'])
            rate=float(a['aggregate_tps'])*calls/512
            bits=float(a['grouped_Gbit'])*rate
            dyn=item['incremental_pJ_read_bit']*bits*.001
            standby=idle*groups*.001
            zero=float(a['input_W'])+(dyn+standby)/.9
            yield dict(groups=groups,load_fF=item['load_fF'],read_Gbps=bits,idle_W=standby,dynamic_W=dyn,
                       input_without_RAM_read_W=zero,max_RAM_pJ_read_bit=(1-zero)*.9*1000/bits,
                       input_with_0p15pJ_RAM_W=zero+bits*.15*.001/.9)

if __name__=='__main__':
    timing,power=parse(Path(sys.argv[1]))
    tmp=Path(sys.argv[1])/'repaired'
    repair=(tmp/'repair.log').read_text().splitlines()
    detail=[r for r in repair if r.startswith(('[WARNING RSZ-0062]','Design area','worst slack'))
            or '(VIOLATED)' in r]
    # Keep the explicit repair target misses separate from library pin checks.
    text=(tmp/'ss.8.0.5.log').read_text()
    first,rest=text.split('\nSLEW\n')
    single=rest.split('Startpoint: ')[1]
    detail+=['','Repaired SS with library limits, 8 fF output loads', first[first.index('Design area'):],
             'Startpoint: '+single, 'EARLY',rest.split('\nEARLY\n')[1]]
    sanitized='\n'.join(s.rstrip() for s in '\n'.join(detail).splitlines())
    assert str(Path.home()) not in sanitized and 'ERROR' not in sanitized
    (HERE/'slow.log').write_text(sanitized.strip()+'\n')
    save(HERE/'timing.csv',timing)
    save(HERE/'power.csv',power)
    save(HERE/'budget.csv',list(budget(power)))
