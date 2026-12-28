"""Summarize finite-state replay, power and per-port timing screens."""
from pathlib import Path
from collections import Counter
import re,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'controller'))
from extract import grab,margin
from system import save

MODES=('repeat8','rotate8','repeat14','rotate14','zeros','quiet')
BUILDS=('p8','p16','compact','early')
CORNERS=('tt','ss','ff')
CASES=('light','base','late','forward','route')

def sample(path,mode):
    header,body=(path/(mode+'.vcd')).read_text().split('$enddefinitions $end')
    times=re.findall(r'^#(\d+)$',body,re.M)
    assert int(times[-1])-int(times[0])==548*6000
    assert f'WINDOW {mode} cycles=548' in (path/(mode+'.check')).read_text()
    log=(path/(mode+'.log')).read_text()
    assert 'FINITE,'+mode+(',0,0,1,0' if mode=='quiet' else ',1920,7680,1,0') in log
    q=grab(r'^\$var wire (?:1408|128) (\S+) q \[',header)
    root=grab(r'^\$var wire 1 (\S+) clk ',header)
    gates=set(re.findall(r'^\$var wire 1 (\S+) ECK ',header,re.M))
    sinks=Counter(re.findall(r'^\$var wire 1 (\S+) CK ',header,re.M))
    assert sum(sinks[x] for x in gates)==480
    rise=Counter()
    state={}
    ups=0
    prev=None
    for line in body.splitlines():
        if not line: continue
        if line[0]=='b' and line.endswith(' '+q):
            val=int(line.split()[0][1:],2)
            if prev is not None: ups+=(val & ~prev).bit_count()
            prev=val
        elif line[1:]==root or line[1:] in gates:
            i=line[1:]
            assert line[0] in '01'
            if line[0]=='1' and state.get(i)=='0': rise[i]+=1
            state[i]=line[0]
    pulses=sum(rise[i]*sinks[i] for i in gates)
    assert prev is not None and rise[root]==548
    assert pulses==(0 if mode=='quiet' else 98304),(path,mode,pulses)
    return dict(rising_Q=ups,sink_edges=pulses,ICGs=len(gates),cycles=548,
                complete_reads=0 if mode=='quiet' else 1920,
                checked_vectors=0 if mode=='quiet' else 7680)

def consumption(parts,build,c,windows):
    totals=[]
    for mode,part in zip(MODES,parts,strict=True):
        assert part.splitlines()[0]==mode
        pins=int(grab(r'^vcd +(\d+)',part))
        assert int(grab(r'^unannotated +(\d+)',part))==0
        a,b,l,t=[float(x)*1e3 for x in grab(r'^Total +(.+)',part).split()[:4]]
        assert abs(a+b+l-t)<1e-5
        totals.append(dict(build=build,corner=c,pattern=mode,annotated=pins,internal_mW=a,
                           switch_mW=b,leak_mW=l,total_mW=t,**windows[mode]))
    for row in totals:
        active=row['pattern']!='quiet'
        delta=(row['total_mW']-totals[-1]['total_mW'])*3288/49152
        yield dict(**row,meter_bits=49152 if active else 0,incremental_pJ_bit=delta if active else '')

def timing(log,build,c,case):
    meta,rest=log.split('SOURCE q*\n')
    q,rest=rest.split('SOURCE take*\n')
    take,rest=rest.split('PORT x*\n')
    data,rest=rest.split('PORT addr*\n')
    addr,ceb=rest.split('PORT ceb*\n')
    rules=meta.split('RULES\n')[1].split('WORST\n')[0]
    out=dict(build=build,corner=c,case=case,area_um2=int(grab(r'^Design area (\d+)',meta)),
             setup_ns=float(grab(r'^worst slack max +([-0-9.]+)',meta)),
             hold_ns=float(grab(r'^worst slack min +([-0-9.]+)',meta)),
             pin_violations=rules.count('(VIOLATED)'),q_setup_ns=margin(q),take_setup_ns=margin(take),
             unannotated=int(grab(r'^Found (\d+) unannotated drivers.',meta)))
    assert len(re.findall(r'^ clkload\d+/Y$',meta,re.M))==out['unannotated']
    for name,txt,n in [('x',data,288),('addr',addr,8),('ceb',ceb,11 if build.startswith('p') else 1)]:
        pins=[line.split() for line in txt.splitlines() if ' (out)' in line]
        assert len(pins)==2*n and len({p[-2] for p in pins})==n
        out[name+'_early_ns']=min(float(p[2]) for p in pins)
        out[name+'_late_ns']=max(float(p[2]) for p in pins)
        out[name+'_slew_ns']=max(float(p[0]) for p in pins)
    ok=out['setup_ns']>=0 and out['hold_ns']>=0 and not out['pin_violations']
    return dict(**out,sta_pass=int(ok),interface_pass=int(ok and out['x_early_ns']>=.1 and
        out['x_late_ns']<=3.9 and out['x_slew_ns']<=.5 and max(out['addr_slew_ns'],out['ceb_slew_ns'])<=.4))

def collect(root,builds=BUILDS):
    times=[]; energy=[]
    for build in builds:
        d=root/build
        if build.startswith('p'): d=d/'final'
        windows={m:sample(d,m) for m in MODES}
        for c in CORNERS:
            for case in CASES:
                log,*parts=(d/f'{c}.{case}.log').read_text().split('ACTIVITY ')
                times.append(timing(log,build,c,case))
                if case=='base':
                    energy.extend(consumption(parts,build,c,windows))
    return times,energy

if __name__=='__main__':
    t,p=collect(Path(sys.argv[1]))
    save(HERE/'timing.csv',t)
    save(HERE/'power.csv',p)
