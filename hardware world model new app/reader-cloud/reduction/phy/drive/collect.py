"""Summarize bridge-driver candidates at fixed framing and 500 MHz."""
from pathlib import Path
import csv,re,sys
src=Path(__file__).resolve().parent
base=Path(sys.argv[1])
tables={s:[] for s in ['timing','ports','power','activity']}
def match(s,p):
    return re.search(p,s,re.M).group(1)

def sta(d,c,l):
    args=dict(build=d.name,corner=c,load_fF=l)
    text,*guard=(d/f'{c}.{l}.sta').read_text().split('GUARD ')
    assert len(guard)==12
    before,rest=text.split('\nRULES\n')
    rules,paths=rest.split('PORTS\n')
    pins=[r.split() for r in paths.split('CRITICAL\n')[0].splitlines() if ' (out)' in r and 'rx_' in r]
    assert len(pins)==262
    def stats(p):
        return dict(min_arrival_ns=min(float(x[-4]) for x in p),max_arrival_ns=max(float(x[-4]) for x in p),
                    min_slew_ns=min(float(x[-6]) for x in p),max_slew_ns=max(float(x[-6]) for x in p))
    for name in ['rx_data','rx_valid','rx_start','rx_error']:
        grp=[p for p in pins if p[-2].startswith(name)]
        tables['ports'].append(dict(**args,port=name,pins=len(grp)//2,**stats(grp)))
    setup,hold=[float(match(before,rf'^worst slack {k} +([-.0-9]+)')) for k in ['max','min']]
    gmin=min(float(v) for a in guard for v in re.findall(r' +([-.0-9]+) +slack ',a))
    errors=rules.count('(VIOLATED)')
    missing=int(match(before,r'^Found (\d+) unannotated drivers'))
    assert len(re.findall(r'^ clkload\d+/Y',before,re.M))==missing
    ok=int(min(setup,hold,gmin)>=0 and errors==0)
    vals=stats(pins)
    tables['timing'].append(dict(**args,area_um2=match(before,r'^Design area (\d+) '),rc_unannotated=missing,
        setup_ns=setup,hold_ns=hold,rule_violations=errors,worst_guard_input_ns=gmin,
        **vals,timing_ok=ok,fits_920ps=int(ok and vals['max_arrival_ns']<=.92)))
    return ok

def edges(folder,mode,p):
    h,b=(folder/f'{mode}_{p}.vcd').read_bytes().split(b'$enddefinitions')
    h=h.split(b'$scope module receiver $end')[1].split(b'$scope')[0]
    def ident(key):
        return re.escape(re.search(rb'^\$var wire \d+ (\S+) '+key+rb' ',h,re.M)[1])
    data=[int(v,2) for v in re.findall(rb'^b(\w+) '+ident(b'rx_data')+rb'$',b,re.M)]
    count=sum((x^y).bit_count() for x,y in zip(data,data[1:]))
    for k in [b'rx_valid',b'rx_start',b'rx_error']:
        count+=len(re.findall(rb'^[01]'+ident(k)+rb'$',b,re.M))-1
    return count

def power(d,l,ok):
    text=(d/f'tt.{l}.power').read_text()
    for a in text.split('ACTIVITY ')[1:]:
        mode,p=a.splitlines()[0].split('_')
        internal,sw,leak,total=[float(v)*1000 for v in match(a,r'^Total +(.+)').split()[:4]]
        if mode=='quiet':
            idle=total
        bit=0 if mode=='quiet' else 208896
        tables['power'].append(dict(build=d.name,corner='tt',load_fF=l,mode=mode,period=p,
            internal_mW=f'{internal:.10g}',switching_mW=f'{sw:.10g}',leakage_mW=f'{leak:.10g}',
            total_mW=f'{total:.10g}',incremental_pJ_bit=f'{(total-idle)*24*int(p)/bit:.10g}' if bit else '',
            pins=match(a,r'^vcd +(\d+)'),unannotated=match(a,r'^unannotated +(\d+)'),
            all_corners_ok=int(ok)))

for name in ['base','b8','b12','b16','f12-96-24','f12-102-32','f16-98-16','f16-102-24',
             'hf12-102-32','hf16-98-16','hf16-102-24']:
    d=base/name
    folder=base/('run'+name)
    sampled=name not in ['base','f12-96-24','f16-98-16']
    if sampled:
        with (folder/'audit.csv').open() as f:
            for a in csv.DictReader(f):
                tables['activity'].append(dict(build=name,**a,bridge_flips=edges(folder,a['mode'],a['period'])))
    for load in [50,100]:
        trial=[sta(d,c,load) for c in ['tt','ss','ff']]
        if sampled:
            power(d,load,all(trial))
for name,rows in tables.items():
    with (src/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(name,len(rows))
