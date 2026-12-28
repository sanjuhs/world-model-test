"""Extract post-route STA and VCD power. Controls only, no memory energy."""
from collections import Counter
import csv
import io
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
MODES=('quiet','write','sparse','cycle','repeat','burst')


def grab(expr,text):
    m=re.search(expr,text,re.M)
    if not m:
        raise ValueError(expr)
    return m.group(1)


def window(folder,mode):
    log=(folder/(mode+'.check')).read_text()
    complete=(folder/(mode+'.log')).read_text()
    assert 'PASS,'+mode in complete
    cycles,reads,writes,vectors=map(int,grab('^WINDOW,'+mode+',(.+)',log).split(','))
    assert f'WINDOW,{mode},{cycles},{reads},{writes},{vectors}' in complete
    header,body=(folder/(mode+'.vcd')).read_text().split('$enddefinitions $end')
    ticks=re.findall(r'^#(\d+)',body,re.M)
    assert int(ticks[-1])-int(ticks[0])==cycles*6000
    q=grab(r'^\$var wire \d+ (\S+) q \[',header)
    root=grab(r'^\$var wire 1 (\S+) clk ',header)
    gates=set(re.findall(r'^\$var wire 1 (\S+) ECK ',header,re.M))
    sinks=Counter(re.findall(r'^\$var wire 1 (\S+) CK ',header,re.M))
    state={}
    counts=Counter()
    rising=0
    prior=None
    for line in body.splitlines():
        if not line:continue
        if line.startswith('b') and line.endswith(' '+q):
            v=int(line.split()[0][1:],2)
            if prior is not None:
                rising+=(v & ~prior).bit_count()
            prior=v
        elif line[1:]==root or line[1:] in gates:
            name=line[1:]
            assert line[0] in '01'
            if state.get(name)=='0' and line[0]=='1':
                counts[name]+=1
            state[name]=line[0]
    pulses=sum(counts[g]*sinks[g] for g in gates)
    assert prior is not None and counts[root]==cycles
    assert len(gates)==18 and sum(sinks[g] for g in gates)==288
    assert pulses==reads*128+vectors*32,(folder,mode,pulses)
    return dict(cycles=cycles,operations=reads+writes,reads=reads,writes=writes,
                vectors_per_stripe=vectors,rising_Q=rising,sink_edges=pulses)


def power(folder,n,c,windows):
    results=[]
    text=(folder/(c+'.power')).read_text()
    for tag,part in zip(MODES,text.split('MODE ')[1:],strict=True):
        assert part.splitlines()[0]==tag
        pins=int(grab(r'^vcd +(\d+)',part))
        assert int(grab(r'^unannotated +(\d+)',part))==0
        i,s,l,total=[float(v)*1000 for v in grab('^Total +(.+)',part).split()[:4]]
        assert abs(total-(i+s+l))<1e-5
        w=windows[tag]
        inc=((total-results[0]['total_mW'])*6*w['cycles']/w['operations']) if results else 0.
        results.append(dict(banks=n,corner=c,mode=tag,total_mW=total,increment_pJ=inc,
                            incremental_pJ_bit=inc/128,**w,annotated=pins,internal_mW=i,
                            switch_mW=s,leak_mW=l))
    return results


def timing(folder,n,c):
    text=(folder/(c+'.screen')).read_text()
    area=int(grab(r'^Design area (\d+)',text))
    drivers=int(grab(r'^Found (\d+) unannotated drivers',text))
    assert drivers==len(re.findall(r'^ clkload\d+/Y$',text,re.M))
    for section in text.split('MODE ')[1:]:
        name=section.splitlines()[0]
        mx=float(grab(r'^worst slack max +([-0-9.]+)',section))
        mn=float(grab(r'^worst slack min +([-0-9.]+)',section))
        rules=section.split('RULES\n')[1].split('DETAIL\n')[0].count('(VIOLATED)')
        ports={}
        for label,block,count in zip(('x','addr','ceb','gweb'),section.split('OUTPUT ')[1:],
                                     (96,8,n,1),strict=True):
            rows=[line.split() for line in block.splitlines() if ' (out)' in line]
            assert len(rows)==2*count,(label,len(rows))
            ports[label+'_early_ns']=min(float(r[2]) for r in rows)
            ports[label+'_late_ns']=max(float(r[2]) for r in rows)
            ports[label+'_slew_ns']=max(float(r[0]) for r in rows)
        hold={'tt':.25,'ss':.50,'ff':.19}[c] if name!='uniform' else .5
        yield dict(banks=n,corner=c,case=name,area_um2=area,hold_budget_ns=hold,setup_ns=mx,
                   hold_ns=mn,violations=rules,dummy_loads=drivers,
                   sta_pass=int(mx>=0 and mn>=0 and rules==0),**ports)


def save(name,rows):
    if '--driven' in sys.argv: name='driven_'+name
    data=io.StringIO(newline='')
    wr=csv.DictWriter(data,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    if '--save' in sys.argv:
        (HERE/name).write_text(data.getvalue())
    else:
        assert (HERE/name).read_text()==data.getvalue(),name


if __name__=='__main__':
    pp,tt=[],[]
    for n in (1,2,4):
        d=Path(sys.argv[1])/f'b{n}'/'repaired'
        windows={m:window(d,m) for m in MODES}
        for c in ('tt','ss','ff'):
            pp.extend(power(d,n,c,windows))
            tt.extend(timing(d,n,c))
    save('power.csv',pp)
    save('timing.csv',tt)
    print(len(pp),'power cases and',len(tt),'timing cases')
