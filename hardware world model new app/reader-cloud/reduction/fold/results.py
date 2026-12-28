"""Summarize testbench, clock edge and power data without exporting vendor files."""
from pathlib import Path
import re, sys
from edges import count
from cases import MODES, scenario
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from system import save
CORNERS=('tt','ss','ff')
LAYOUTS=('plain','split8','split16')


def grab(pattern,text):
    return re.search(pattern,text,re.M)[1]


def pins(data):
    return [s.split() for s in data.splitlines() if s.endswith(' (out)')]


def arrivals(root):
    for c in CORNERS:
        values=pins((root/(c+'.arrival')).read_text())
        assert len(values)==2*37
        for name in ('commit','out_valid','fault','out_value','out_exp'):
            group=[v for v in values if v[-2].split('[')[0]==name]
            yield dict(corner=c,output=name,pins=len(group)//2,
                       earliest_ns=min(float(x[2]) for x in group),
                       latest_ns=max(float(x[2]) for x in group),
                       max_slew_ns=max(float(x[0]) for x in group))


def stats(folder,variant,profile):
    for c in CORNERS:
        timing,*methods=(folder/(c+'.log')).read_text().split('METHOD ')
        ports=pins(timing.split('PORTS\n')[1].split('CRITICAL\n')[0])
        assert len(ports)==136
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
        yield timing_row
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


def gather(root):
    checks,wave,timing,power=[],[],[],[]
    for name in ('rtl',*LAYOUTS,'paired'):
        if name=='rtl':
            folder=root/'rtl'
        elif name=='paired':
            folder=root/'split16'/'repaired'/'fix'/'paired'
        else:
            folder=root/name/'repaired'/'fix'
        for mode in MODES:
            if name=='paired' and mode not in ('random','quantized','quiet','edge','stall2','stall3','abort','bad_scale'):
                continue
            rows,start,t=scenario(mode)
            check=(folder/(mode+'.check')).read_text()
            assert f"PASS {mode} cycles={t['cycles']} outputs={t['outputs']} fault={t['fault']}" in check
            checks.append(dict(build=name,**t,
                first_commit=next((i for i,r in enumerate(rows) if r[9] and not r[10]),None),
                first_output=next((i for i,r in enumerate(rows) if r[11]),None),
                first_last=next((i for i,r in enumerate(rows) if r[12]),None)))
        if name=='rtl':
            continue
        for mode in ('quiet','random','quantized'):
            n=0 if mode=='quiet' else 128
            assert f'cycles=274 inputs={n} outputs={n//8}' in (folder/(mode+'.activity')).read_text()
            stamps=re.findall(rb'^#(\d+)$',(folder/(mode+'.vcd')).read_bytes(),re.M)
            assert int(stamps[-1])-int(stamps[0])==1644000
            wave.append(dict(build=name,**count(folder,mode)))
        profiles=[('paired',folder)] if name=='paired' else [
            ('pre_fix',folder.parent),('fixed',folder),('window',folder/'window')]
        for profile,path in profiles:
            for row in stats(path,'split16' if name=='paired' else name,profile):
                (power if 'total_mW' in row else timing).append(row)
    for filename,records in [('replays',checks),('edges',wave),('timing',timing),('power',power),
                              ('arrival',list(arrivals(root)))]:
        save(HERE/(filename+'.csv'),records)
        print(filename,len(records))


if __name__=='__main__':
    gather(Path(sys.argv[1]))
