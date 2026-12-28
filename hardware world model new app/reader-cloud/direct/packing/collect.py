"""Reduce per-load STA and virtual-clock replay reports."""
from pathlib import Path
from collections import Counter
import csv
import re
import sys

root=Path(sys.argv[1])
src=Path(__file__).resolve().parent
tables={'activity':[],'timing':[],'power':[],'window':[],'sinks':[]}
modes=['quiet','random','aligned','late','small','zeros']

def val(t,p):
    return re.search(p,t,re.M).group(1)

def slacks(t):
    return [float(val(t,rf'^worst slack {k} +([-.0-9]+)')) for k in ['max','min']]

def active(d,kind,mode):
    m,cycles,words,edges=val((d/f'{mode}.check').read_text(),r'^PASS,(.+)$').split(',')
    assert m==mode and cycles=='784'
    h,b=(d/f'{mode}.vcd').read_text().split('$enddefinitions')
    gates=re.findall(r'^\$var wire 1 (\S+) ECK ',h,re.M)
    clk=val(h,r'^\$var wire 1 (\S+) clk ')
    counts=Counter(b.splitlines())
    assert counts['1'+clk]==784
    ts=re.findall(r'^#(\d+)$',b,re.M)
    assert int(ts[-1])-int(ts[0])==784*6000
    observed=Counter(counts['1'+g] for g in gates)
    group=6 if kind=='tree' else 0
    root_edges=0 if mode=='quiet' or group==0 else (32 if mode=='aligned' else 40)
    expected=Counter({0:100+group}) if mode=='quiet' else Counter({4:96,96:4})
    if root_edges:
        expected[root_edges]=6
    assert observed==expected
    tables['activity'].append(dict(build=kind,mode=mode,cycles=784,words=words,
        output_flips=edges,gates=len(gates),clock_rises=784,root_rises_each=root_edges,
        write_rises_each=0 if mode=='quiet' else 4,result_rises_each=words))

def measure(d,kind,c,load):
    args=dict(build=kind,corner=c,load_fF=load)
    text=(d/f'{c}.{load}.full').read_text()
    meta,*activity=text.split('ACTIVITY ')
    assert [a.splitlines()[0] for a in activity]==modes
    info,*points=meta.split('POINT ')
    area=val(info,r'^Design area (\d+) ')
    missing=int(val(info,r'^Found (\d+) unannotated drivers'))
    assert len(re.findall(r'^ clkload\d+/Y',info,re.M))==missing
    for point in points:
        budget,l=point.splitlines()[0].split()
        assert int(l)==load
        setup,hold=slacks(point)
        rules,paths=point.split('RULES\n')[1].split('PORTS\n')
        errors=rules.count('(VIOLATED)')
        ports=[s.split() for s in paths.split('CRITICAL')[0].splitlines() if ' (out)' in s]
        assert len(ports)==138,len(ports)
        ok=int(min(setup,hold)>=0 and errors==0)
        if budget=='2.5':
            timing_ok=ok
        tables['timing'].append(dict(**args,budget_ns=budget,area_um2=area,
            rc_unannotated=missing,setup_ns=setup,hold_ns=hold,reported_violations=errors,
            min_arrival_ns=min(float(p[-4]) for p in ports),max_arrival_ns=max(float(p[-4]) for p in ports),
            min_slew_ns=min(float(p[-6]) for p in ports),max_slew_ns=max(float(p[-6]) for p in ports),
            timing_ok=ok))
    for a in activity:
        mode=a.splitlines()[0]
        internal,sw,leak,total=[1000*float(v) for v in val(a,r'^Total +(.+)').split()[:4]]
        if mode=='quiet':
            idle=total
        tables['power'].append(dict(**args,mode=mode,vectors=0 if mode=='quiet' else 4,
            internal_mW=f'{internal:.10g}',switching_mW=f'{sw:.10g}',leak_mW=f'{leak:.10g}',
            total_mW=f'{total:.10g}',increment_pJ=f'{(total-idle)*1176:.10g}' if mode!='quiet' else '',
            annotated_pins=val(a,r'^vcd +(\d+)'),unannotated=val(a,r'^unannotated +(\d+)'),
            timing_ok=timing_ok))

def boundaries(d,c):
    for layer,path in [('fold_to_packer',d/f'{c}.arrival'),('packer_to_hop',d/'local'/f'{c}.local')]:
        meta,*points=path.read_text().split('POINT ')
        if layer=='packer_to_hop':
            sinks=[float(line.split()[0])*1000 for line in meta.splitlines() if ' (in)' in line]
            assert len(sinks)==156
            tables['sinks'].append(dict(corner=c,interface=layer,pins=78,peak_fF=round(max(sinks),4)))
        for point in points:
            late,slew=point.splitlines()[0].split()
            setup,hold=slacks(point)
            h,s=[float(x) for x in re.findall(r' +([-.0-9]+) +slack ',point)]
            tables['window'].append(dict(corner=c,interface=layer,max_input_ns=late,max_slew_ns=float(slew),
                setup_ns=setup,hold_ns=hold,input_setup_ns=s,input_hold_ns=h))
    caps={}
    with (d/f'{c}.pins').open() as f:
        for line in f:
            if ' (in)' in line:
                k=line.split()[-2]
                caps[k]=max(caps.get(k,0),float(line.split()[0])*1000)
    assert len(caps)==183,len(caps)
    tables['sinks'].append(dict(corner=c,interface='fold_to_packer',pins=183,peak_fF=round(max(caps.values()),4)))

for kind in ['tree']:
    d=root/'repaired'
    assert 'PASS,test' in (d/'test.check').read_text()
    for mode in modes:
        active(d,kind,mode)
    for c in ['tt','ss','ff']:
        for load in [30,60,100]:
            measure(d,kind,c,load)
        if kind=='tree':
            boundaries(d,c)
for name,rows in tables.items():
    with (src/f'{name}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(name,len(rows))

periods=[]
for p in [138,150,160,196]:
    d=root/'repaired'/f'period{p}'
    for a in (d/'tt.100.full').read_text().split('ACTIVITY ')[1:]:
        mode=a.splitlines()[0]
        n,cycles,words,edges=val((d/f'{mode}.check').read_text(),r'^PASS,(.+)$').split(',')
        assert n==mode and int(cycles)==4*p
        assert int(val(a,r'^unannotated +(\d+)'))==0
        total=float(val(a,r'^Total +(.+)').split()[3])*1000
        if mode=='quiet':
            idle=total
        periods.append(dict(period=p,mode=mode,wait=min(114,p-34) if mode=='late' else 0,
            cycles=cycles,words=words,output_flips=edges,total_mW=round(total,10),
            increment_pJ=round((total-idle)*p*6,8) if mode!='quiet' else ''))
with (src/'periods.csv').open('w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=periods[0],lineterminator='\n')
    out.writeheader()
    out.writerows(periods)
