"""Extract bridge STA, pin envelopes, clock edge coverage and power from scratch."""
from pathlib import Path
from collections import Counter
import sys,re

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from system import save
NAMES=('fast16','both8','both12','both16','both24','loaded8','loaded12','loaded16','loaded24')
PACES=('both16','loaded16','loaded24')
CORNERS=('tt','ss','ff')

def first(text,expr):
    m=re.search(expr,text,re.M)
    assert m,expr
    return m[1]

def activity(p,mode):
    types=set(re.findall(r'^ DFFQ\w+ (\w+) ',(p/'gates.v').read_text(),re.M))
    assert len(types)==949
    lines=(p/(mode+'.vcd')).read_text()
    header,body=lines.split('$enddefinitions $end')
    sinks=Counter()
    gates=set()
    for line in header.splitlines():
        if line.startswith('$scope module '): module=line.split()[2]
        if line.startswith('$var wire 1 '):
            key,name=line.split()[3:5]
            if name=='CK' and module in types:sinks[key]+=1
            if name=='ECK':gates.add(key)
            if name=='clk' and module in ('cross_clock','dut'):fast=key
            if name=='slow_clk' and module in ('cross_clock','dut'):slow=key
    assert sum(sinks.values())==len(types)
    edges=Counter()
    track=set(sinks)|{fast,slow}
    prev={}
    for line in body.splitlines():
        if line and line[0] in '01zx' and line[1:] in track:
            key=line[1:]
            assert line[0] in '01'
            if line[0]=='1' and prev.get(key)=='0':edges[key]+=1
            prev[key]=line[0]
    stamps=list(map(int,re.findall('^#([0-9]+)',body,re.M)))
    assert stamps[-1]-stamps[0]==2000*edges[fast]==6000*edges[slow],(p,mode,stamps[0],stamps[-1],edges[fast],edges[slow])
    # Clock sinks outside a gated net must see either the root 500 MHz
    # clock or the related 166.7 MHz one. Check this rather than inferring
    # their activity from the number of clock gates.
    assert all(edges[x] in (edges[fast],edges[slow]) for x in set(sinks)-gates)
    return dict(mode=mode,fast=edges[fast],slow=edges[slow],gates=len(gates),dffs=len(types),
                gated=sum(sinks[x] for x in gates),fanout=max(sinks[x] for x in gates),
                gated_rises=sum(sinks[x]*edges[x] for x in gates),
                all_rises=sum(sinks[x]*edges[x] for x in sinks))

def power(text):
    for block in text.split('ACTIVITY ')[1:]:
        mode=block.splitlines()[0].strip()
        vcd=int(first(block,r'^vcd\s+(\d+)'))
        missing=int(first(block,r'^unannotated\s+(\d+)'))
        assert missing==0
        v=[float(x)*1000 for x in first(block,r'^Total\s+(.+)').split()[:4]]
        yield dict(mode=mode,annotated=vcd,missing=missing,internal_mW=v[0],
                   switching_mW=v[1],leakage_mW=v[2],total_mW=v[3])

def slack(text):
    a,b=(float(first(text,rf'^worst slack {side} ([-.0-9]+)')) for side in ('max','min'))
    violations=text.count('(VIOLATED)')
    return dict(setup_ns=a,hold_ns=b,violations=violations,ok=int(min(a,b)>=0 and violations==0))

def limits(text):
    for group in text.split('COST ')[1:]:
        limit=float(group.splitlines()[0])
        yield dict(latest_ns=limit,**slack(group.split('LIMIT')[0]))

def pins(txt,inputs):
    a={}
    for line in txt.splitlines():
        if not line.endswith('(in)' if inputs else '(out)'): continue
        vals=line.split()
        name=vals[-2]
        load=float(vals[0])*1000 if inputs else 0.
        slew=float(vals[-6])
        # Bridge slow clock first rises at 1 ns in the fast reference.
        # Output arrival reports include this origin.
        rel=float(vals[-4])-(0 if inputs else 1)
        a.setdefault(name,[]).append((load,slew,rel))
    for pin,pts in a.items():
        assert len(pts)==2,(pin,pts)
        yield pin,max(v[0] for v in pts),min(v[1] for v in pts),max(v[1] for v in pts),min(v[2] for v in pts),max(v[2] for v in pts)

def collect(root):
    times=[];act=[];costs=[];screens=[];arc=[];links=[]
    for c in CORNERS:
        a=list(pins((root/(c+'.pins')).read_text(),True))
        assert len(a)==131
        for name,load,*_ in a:
            # Three replicas receive each stripe. Abort is common to nine.
            count=9 if name=='rx_error' else 3
            links.append(dict(build='tap16',corner=c,pin=name,fanout=count,sink_fF=load*count))
        for r in limits((root/(c+'.engine')).read_text()):
            arc.append(dict(build='tap16',corner=c,**r))
    for name in NAMES:
        p=root/name/'repaired'
        checks=(p/'checks.txt').read_text()
        assert checks.count('results=768 MACs=49152')==9 and 'PASS 3-way abort' in checks
        modes=['random','quantized','quiet']
        if name in PACES:
            for mode in ('random','quantized','maskwalk','escapes'):
                for interval in (138,196):
                    tag=mode+'_'+str(interval)
                    assert f'PASS,{mode},{interval},0,4896,36' in (p/(tag+'.pass')).read_text()
                    modes.append(tag)
        for tag in modes:
            act.append(dict(build=name,**activity(p,tag)))
        for c in CORNERS:
            prefix=dict(build=name,corner=c)
            t=(p/('activity.'+c+'.log')).read_text()
            times.append(dict(**prefix,area_um2=int(first(t,r'Design area (\d+)')),
                              rc_missing=int(first(t,r'Found (\d+) unannotated drivers')),
                              **slack(t.split('DESIGN_RULES')[0].split('Startpoint:')[0]+
                                      t.split('DESIGN_RULES')[1].split('ACTIVITY')[0])))
            for method in ('clock','activity','paced'):
                if method=='paced' and name not in PACES:continue
                report=p/(c+'.pace' if method=='paced' else method+'.'+c+'.log')
                for r in power(report.read_text()):
                    costs.append(dict(**prefix,method=method,**r))
            for window in (p/(c+'.env')).read_text().split('WINDOW ')[1:]:
                firstline,*_=window.splitlines()
                early,late,load=map(float,firstline.split())
                screens.append(dict(**prefix,early_ns=early,late_ns=late,load_fF=load*1000,
                                    **slack(window.split('WORST')[0])))
            if name.startswith('loaded'):
                text=(p/(c+'.chain')).read_text()
                for r in limits(text):arc.append(dict(**prefix,**r))
                a=list(pins(text.split('OUTLETS')[0],True))
                assert len(a)==131
                for pin,load,*_ in a:links.append(dict(**prefix,pin=pin,fanout=1,sink_fF=load))
                out=list(pins(text.split('OUTLETS')[1].split('COST ')[0],False))
                assert len(out)==391
                times[-1].update(early_ns=min(x[4] for x in out),late_ns=max(x[5] for x in out),
                        min_slew_ns=min(x[2] for x in out),max_slew_ns=max(x[3] for x in out))
            else:
                times[-1].update(early_ns='',late_ns='',min_slew_ns='',max_slew_ns='')
    for key,data in [('timing',times),('activity',act),('power',costs),
                     ('windows',screens),('chain',arc),('sinks',links)]:
        save(HERE/(key+'.csv'),data)
        print(key,len(data))

if __name__=='__main__': collect(Path(sys.argv[1]))
