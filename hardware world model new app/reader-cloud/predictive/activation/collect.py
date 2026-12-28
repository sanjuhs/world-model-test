"""Reduce predictive corner logs and verify the original activation workload."""
from collections import defaultdict
from pathlib import Path
import re
import sys

src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'replay'))
from count import traces,saved,WAVES
work=Path(sys.argv[1])
WAVES['compact']=('quiet','repeat8','rotate8','repeat14','rotate14','zeros')


def find(pattern,text):
    return re.search(pattern,text,re.M)[1]


def activities():
    out={}
    for trace in traces('compact',work/'gates.v',work):
        trace['scope']='run/reader'
        mode=trace['mode']
        ns=mode!='quiet'
        assert trace['clk_rises']==548 and trace['gated']==480 and trace['gates']==30
        assert trace['gated_ff_rises']==98304*ns
        report=(work/f'{mode}.log').read_text()
        assert f'FINITE,{mode},{1920*ns},{7680*ns},1,0' in report
        assert f'WINDOW {mode} cycles=548' in (work/f'{mode}.check').read_text()
        head,body=(work/f'{mode}.vcd').read_bytes().split(b'$enddefinitions $end')
        def read_bus(name,width):
            pin=re.search(rb'^\$var wire '+str(width).encode()+rb' (\S+) '+name+rb' ',head,re.M)[1]
            return [int(v,2) for v in re.findall(rb'^b(\w+) '+re.escape(pin)+rb'$',body,re.M)]
        q=read_bus(b'q',128)
        q_up=sum((b&~a).bit_count() for a,b in zip(q,q[1:]))
        if ns:
            x=read_bus(b'x',288)
            flips=sum((a^b).bit_count() for a,b in zip(x,x[1:]))
        else:
            flips=0
        out[mode]=dict(**trace,complete_reads=1920*ns,checked_vectors=7680*ns,
                       meter_bits=49152*ns,rising_Q=q_up,x_flips=flips)
    return out


def screens():
    timing=[]
    ports=[]
    inputs=[]
    for report in sorted(work.glob('*.sta')):
        corner,profile,_=report.name.split('.')
        text=report.read_text()
        body,tail=text.split('PORTS\n')
        out,inc=tail.split('INPUTS\n')
        meta=dict(profile=profile,corner=corner)
        loads=find(r'^PROFILE \w+ (.*)',text)
        x,mem,q_late,q_slew,take,q_early,hold_limit=map(int,loads.split())
        fault=3 if profile in ['local','localguard','fasttake','linked'] else 8
        missing=int(find(r'^Found (\d+) unannotated drivers',body))
        assert missing==len(re.findall(r'^ clkload\d+/Y',body,re.M))
        g=defaultdict(list)
        for line in out.splitlines():
            if ' (out)' not in line:
                continue
            r=line.split()
            g[r[-2].split('[')[0]].append((float(r[-4]),float(r[-6])))
        assert sum(map(len,g.values()))==602 and len(g['x'])==576
        for pin,data in sorted(g.items()):
            load={'x':x,'addr':mem,'ceb':mem,'fault':fault}.get(pin,8)
            ports.append(dict(**meta,port=pin,width=len(data)//2,pin_load_fF=load,
                     min_ps=min(z[0] for z in data),max_ps=max(z[0] for z in data),
                     slew_min_ps=min(z[1] for z in data),slew_max_ps=max(z[1] for z in data)))
        caps={}
        for line in inc.splitlines():
            if ' (in)' in line:
                p=line.split()
                caps[p[-2]]=max(caps.get(p[-2],0),float(p[0]))
        assert len(caps)==157
        for label in ['q','take','trios','switch_at','rst_n','start']:
            a=[v for k,v in caps.items() if k.split('[')[0]==label]
            inputs.append(dict(**meta,port=label,width=len(a),mean_fF=round(sum(a)/len(a),6),peak_fF=max(a)))
        worst=max(v[1] for p in g.values() for v in p)
        setup,hold=[float(find('^worst slack '+t+r' +([-0-9.]+)',body)) for t in ['max','min']]
        errors=body.split('RULES\n')[1].split('PATHS\n')[0].count('(VIOLATED)')
        sta_ok=not errors and min(setup,hold)>=0
        screen_ok=sta_ok and max(worst,q_slew)<=320 and max(z[1] for z in g['x'])<=300
        timing.append(dict(**meta,x_fF=x,mem_fF=mem,fault_fF=fault,q_late_ps=q_late,q_slew_ps=q_slew,
            take_late_ps=take,take_early_ps=200 if profile=='linked' else 100,
            take_min_slew_ps=10 if profile in ['fasttake','linked'] else 150,
            q_early_ps=q_early,hold_mem_ps=hold_limit,
            area_um2=find(r'^Design area (\d+)',body),rc_missing=missing,setup_ps=setup,hold_ps=hold,
            rule_violations=errors,worst_output_slew_ps=worst,sta_ok=int(sta_ok),screen_ok=int(screen_ok)))
    assert len(timing)==42
    return timing,ports,inputs


def meter(timing,windows):
    rows=[]
    for report in sorted(work.glob('*.power')):
        profile=report.stem
        ok=all(t['screen_ok'] for t in timing if t['profile']==profile)
        for section in report.read_text().split('METHOD ')[1:]:
            method=section.splitlines()[0]
            for block in section.split('ACTIVITY ')[1:]:
                pattern=block.splitlines()[0]
                a=windows[pattern]
                n=a['meter_bits']
                pins=int(find(r'^vcd +(\d+)',block))
                assert int(find(r'^unannotated +(\d+)',block))==0
                internal,switch,leak,total=[float(v)*1e3 for v in find(r'^Total +(.+)',block).split()[:4]]
                if pattern=='quiet':
                    idle=total
                rows.append(dict(profile=profile,method=method,corner='TT',pattern=pattern,
                    annotated=pins,internal_mW=f'{internal:.10g}',switch_mW=f'{switch:.10g}',
                    leak_mW=f'{leak:.10g}',total_mW=f'{total:.10g}',rising_Q=a['rising_Q'],
                    meter_bits=n,incremental_pJ_bit=f'{(total-idle)*3288/n:.12g}' if n else '',
                    incremental_pJ_read=f'{(total-idle)*3288/384:.12g}' if n else '',all_corners_ok=int(ok)))
    assert len(rows)==60
    return rows


def repairs():
    for label in ['route','fixSS','fixFF']:
        s=(work/(label+'.log')).read_text()
        logged=re.findall(r'^worst slack max +([-.0-9]+)\nworst slack min +([-.0-9]+)',s,re.M)
        yield dict(stage=label,area_um2=find(r'^Design area (\d+)',s),first_setup_ps=logged[0][0],
            first_hold_ps=logged[0][1],final_setup_ps=logged[-1][0],final_hold_ps=logged[-1][1])


if __name__=='__main__':
    t,p,i=screens()
    a=activities()
    for label,data in [('timing',t),('ports',p),('inputs',i),('activity',list(a.values())),
                       ('repairs',list(repairs())),('power',meter(t,a))]:
        saved(src/(label+'.csv'),data)
        print(label,len(data))
