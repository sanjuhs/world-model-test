"""Fold output loading from routed reports, with independent VCD edge counts."""
from pathlib import Path
import re,csv,sys

src=Path(__file__).resolve().parent
root=Path(sys.argv[1])
sta,pwr,act=[],[],[]
modes=['quiet','random','quantized']

def get(s,p):
    return re.search(p,s,re.M).group(1)

def activity(db,build,m):
    h,b=(db/f'{m}.vcd').read_text().split('$enddefinitions')
    def ident(n):
        return re.escape(get(h,r'^\$var wire \d+ (\S+) '+n+r' '))
    data=re.findall(r'^b(\w+) '+ident('out_value')+'$',b,re.M)
    values=[int(s,2)&((1<<60)-1) for s in data]
    edges=sum((x^y).bit_count() for x,y in zip(values,values[1:]))
    valid=len(re.findall('^[01]'+ident('out_valid')+'$',b,re.M))-1
    clocks=len(re.findall('^1'+ident('clk')+'$',b,re.M))
    assert clocks==274
    act.append(dict(build=build,activity=m,cycles=clocks,data_flips=edges,valid_flips=valid,
                    test_cases=19 if build=='driver' else ''))

def point(build,c,l):
    common=dict(build=build,corner=c,load_fF=l)
    text=(root/build/f'{c}.{l}'/'log').read_text()
    meta,*activity=text.split('ACTIVITY ')
    assert [a.splitlines()[0] for a in activity]==modes
    before,rest=meta.split('\nRULES\n')
    rules,rest=rest.split('PORTS\n')
    ports=rest.split('CRITICAL\n')[0]
    pins=[r.split() for r in ports.splitlines() if ' (out)' in r and
        ('out_valid' in r or ('out_value[' in r and int(r.split('out_value[')[1].split(']')[0])<60))]
    assert len(pins)==122
    setup,hold=[float(get(before,rf'^worst slack {k} +([-.0-9]+)')) for k in ['max','min']]
    errors=rules.count('(VIOLATED)')
    missing=int(get(before,r'^Found (\d+) unannotated drivers'))
    assert len(re.findall(r'^ clkload\d+/Y',before,re.M))==missing
    early,late=[f(float(r[-4]) for r in pins) for f in (min,max)]
    slow,fast=[f(float(r[-6]) for r in pins) for f in (max,min)]
    ok=int(min(setup,hold)>=0 and errors==0)
    accepts=int(ok and early>=.20 and late<=2.5 and fast>=.05 and slow<=.471)
    sta.append(dict(**common,area_um2=get(before,r'^Design area (\d+) '),rc_unannotated=missing,
        setup_ns=setup,hold_ns=hold,rule_violations=errors,min_arrival_ns=early,max_arrival_ns=late,
        min_slew_ns=fast,max_slew_ns=slow,timing_ok=ok,inside_packer_window=accepts))
    for a in activity:
        m=a.splitlines()[0]
        internal,sw,leak,total=[float(x)*1000 for x in get(a,r'^Total +(.+)').split()[:4]]
        if m=='quiet':
            idle=total
        n=128 if m!='quiet' else 0
        pwr.append(dict(**common,activity=m,cycles=274,inputs=n,outputs=n//8,
           internal_mW=f'{internal:.10g}',switching_mW=f'{sw:.10g}',leakage_mW=f'{leak:.10g}',
           total_mW=f'{total:.10g}',incremental_pJ_input=f'{(total-idle)*1644/n:.11g}' if n else '',
           incremental_pJ_MAC=f'{(total-idle)*1644/n/64:.11g}' if n else '',
           pins=get(a,r'^vcd +(\d+)'),unannotated=get(a,r'^unannotated +(\d+)'),
           timing_ok=ok,inside_packer_window=accepts))

assert len(re.findall(r'^PASS ',(root/'driver/repaired/fix/checked.log').read_text(),re.M))==19
for build in ['base','driver']:
    for m in modes:
        activity(root/build/'tt.100',build,m)
    for c in ['tt','ss','ff']:
        for l in (5,60,100,150,200):
            point(build,c,l)
sink=[]
for c in ['tt','ss','ff']:
    text=(root/f'{c}.sink').read_text()
    for a in text.split('SLEW ')[1:]:
        slew=float(a.splitlines()[0])
        setup,hold=[float(get(a,rf'^worst slack {k} +([-.0-9]+)')) for k in ['max','min']]
        h,s=[float(x) for x in re.findall(r' +([-.0-9]+) +slack ',a)]
        sink.append(dict(corner=c,min_slew_ns=slew,max_slew_ns=.600,setup_ns=setup,hold_ns=hold,
                         input_setup_ns=s,input_hold_ns=h))
for name,rows in [('timing',sta),('power',pwr),('activity',act),('receiver',sink)]:
    with (src/f'{name}.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    print(name,len(rows))
