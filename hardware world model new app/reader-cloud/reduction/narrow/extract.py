"""Extract verified clocks, latency, switching and STA, without vendor artifacts."""
from pathlib import Path
import re,sys
from stimulus import HERE,NAMES,WAVES,generate
from clocks import count,boundary
sys.path.insert(0,str(HERE.parents[1]))
from system import save
CORNERS=('tt','ss','ff')
LAYOUTS=('full','full20','split8','split16','shift12','shift16','shift20')


def grab(pattern,text):
    return re.search(pattern,text,re.M)[1]


def pins(data):
    return [s.split() for s in data.splitlines() if s.endswith(' (out)')]


def stats_for_layout(folder,variant,profile):
    for c in CORNERS:
        timing,*methods=(folder/(c+'.log')).read_text().split('METHOD ')
        ports=pins(timing.split('PORTS\n')[1].split('CRITICAL\n')[0])
        assert len(ports)==(136 if variant.startswith('full') else 88)
        rules=timing.split('RULES\n')[1].split('PORTS\n')[0]
        lost=int(grab(r'^Found (\d+) unannotated drivers',timing))
        assert len(re.findall(r'^ clkload\d+/Y$',timing,re.M))==lost
        timing_row=dict(variant=variant,profile=profile,corner=c,
                         area_um2=int(grab(r'^Design area (\d+)',timing)),rc_missing=lost,
                         setup_ns=float(grab(r'^worst slack max +([-0-9.]+)',timing)),
                         hold_ns=float(grab(r'^worst slack min +([-0-9.]+)',timing)),
                         violations=rules.count('(VIOLATED)'),
                         out_min_ns=min(float(p[2]) for p in ports),
                         out_max_ns=max(float(p[2]) for p in ports),
                         out_slew_ns=max(float(p[0]) for p in ports))
        if profile!='window':
            pins36=[p for p in ports if p[-2]=='out_valid' or
                    (p[-2].startswith('out_value[') and int(p[-2][10:-1])<36)]
            assert len(pins36)==74
            early=min(float(p[2]) for p in pins36)
            late=max(float(p[2]) for p in pins36)
            fast=min(float(p[0]) for p in pins36)
            slow=max(float(p[0]) for p in pins36)
            ok=min(timing_row['setup_ns'],timing_row['hold_ns'])>=0 and not timing_row['violations']
            timing_row.update(to_packer_min_ns=early,to_packer_max_ns=late,
                              to_packer_min_slew_ns=fast,to_packer_max_slew_ns=slow,
                              in_packer_window=int(ok and early>=.2 and late<=2.5 and fast>=.05 and slow<=.471))
        yield dict(timing_row)
        for method in methods:
            method,*runs=method.split('ACTIVITY ')
            for line in runs:
                mode=line.splitlines()[0]
                assert int(grab(r'^unannotated +(\d+)',line))==0
                cov=int(grab(r'^vcd +(\d+)',line))
                a,b,l,p=[1000*float(x) for x in grab('^Total +(.+)',line).split()[:4]]
                assert abs(p-a-b-l)<.00002
                inputs=0 if mode=='quiet' else 128
                if inputs==0:
                    idle=p
                inc=(p-idle)*1644/inputs if inputs else None
                yield dict(**timing_row,method=method.strip(),activity=mode,
                           cycles=274,inputs=inputs,outputs=inputs//8,
                           pins=cov,internal_mW=a,switching_mW=b,leakage_mW=l,total_mW=p,
                           incremental_pJ_input=inc,incremental_pJ_MAC=inc/64 if inc else None,
                           full_pJ_input=p*1644/inputs if inputs else None)


def gather(root,loaded=False):
    checks,wave,timing,power=[],[],[],[]
    states={(mode,wide):generate(mode,wide) for mode in NAMES for wide in (False,True)}
    names=('shift20','driven') if loaded else ('rtl','shift_rtl',*LAYOUTS)
    for name in names:
        folder=root/name
        if name not in ('rtl','shift_rtl'):
            folder=folder/'repaired'/'fix'
        for mode in NAMES:
            rows,start,stats=states[mode,name.startswith('full')]
            check=(folder/(mode+'.check')).read_text()
            line=f"PASS {mode} cycles={stats['cycles']} outputs={stats['outputs']} fault={stats['fault']}"
            assert line in check
            checks.append(dict(build=name,**stats,
                first_commit=next((i for i,r in enumerate(rows) if r[9] and not r[10]),None),
                first_output=next((i for i,r in enumerate(rows) if r[11]),None),
                first_last=next((i for i,r in enumerate(rows) if r[12]),None)))
        if name in ('rtl','shift_rtl'):
            continue
        for mode in WAVES:
            n=0 if mode=='quiet' else 128
            assert f'cycles=274 inputs={n} outputs={n//8}' in (folder/(mode+'.activity')).read_text()
            stamps=re.findall(rb'^#(\d+)$',(folder/(mode+'.vcd')).read_bytes(),re.M)
            assert int(stamps[-1])-int(stamps[0])==1644000
            wave.append(dict(build=name,**count(folder,mode)))
            if loaded:
                wave[-1].update(boundary(folder,mode))
        for profile in (('5','60','100','150','200') if loaded else ('window',)):
            for record in stats_for_layout(folder/profile,name,profile):
                if loaded:
                    record['load_fF']=int(record.pop('profile'))
                (power if 'total_mW' in record else timing).append(record)
    prefix='handoff_' if loaded else ''
    for filename,records in [('replays',checks),('edges',wave),('timing',timing),('power',power)]:
        save(HERE/(prefix+filename+'.csv'),records)
        print(prefix+filename,len(records))


if __name__=='__main__':
    gather(Path(sys.argv[1]))
    if '--handoff' in sys.argv:
        gather(Path(sys.argv[1]),True)
