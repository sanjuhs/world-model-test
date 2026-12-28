"""Post-process gate-level replay, per-input timing and controller power."""
from pathlib import Path
from collections import Counter
import re
import csv
import sys

src=Path(__file__).resolve().parent
work=Path(sys.argv[1])
builds=['g15','g30','g60']
corners=['tt','ss','ff']
tables={}


def append(label, **fields):
    tables.setdefault(label,[]).append(fields)


def save():
    for name,rows in tables.items():
        with (src/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            for row in rows:
                w.writerow({k:f'{v:.11g}' if isinstance(v,float) else v for k,v in row.items()})
        print(name,len(rows))


def first(s,pattern):
    return re.search(pattern,s,re.M)[1]


def slacks(s):
    return tuple(float(first(s,rf'^worst slack {kind} +([-.0-9]+)')) for kind in ['max','min'])


def pins(s):
    return {p.split()[-2]:float(p.split()[0])*1000 for p in s.splitlines() if ' (in)' in p}


def timing(tag,c,load):
    text=(work/tag/f'{c}.{load}.rpt').read_text().split('ACTIVITY ')[0]
    before,rest=text.split('RULES\n')
    rules,rest=rest.split('PORTS\n')
    ports,rest=rest.split('INPUTS\n')
    inp,rest=rest.split('ICGE\n')
    checks=rest.split('PATHS\n')[0]
    args=dict(build=tag,corner=c,load_fF=load)
    assert first(before,r'^Found (\d+) unannotated drivers')=='1' and 'clkload0/Y' in before
    lines=[p.split() for p in ports.splitlines() if ' (out)' in p]
    assert len(lines)==10
    for pin in sorted({p[-2] for p in lines}):
        selected=[p for p in lines if p[-2]==pin]
        t=[float(p[-4]) for p in selected]
        v=[float(p[-6]) for p in selected]
        assert len(t)==2
        append('ports',**args,port=pin,early_ns=min(t),late_ns=max(t),slew_min_ns=min(v),slew_max_ns=max(v))
    if load==5:
        cap=pins(inp)
        assert len(cap)==64
        for k in range(64):
            append('pins',**args,bit=k,cap_fF=cap[f'in_data[{k}]'])
    setup,hold=slacks(before)
    icg=[float(z) for z in re.findall(r' +([-.0-9]+) +slack ',checks)]
    assert len(icg)==2*int(first(checks,r'^GATES (\d+)'))
    err=rules.count('(VIOLATED)')
    append('timing',**args,area_um2=first(before,r'^Design area (\d+) '),
           setup_ns=setup,hold_ns=hold,enable_worst_ns=min(icg),violations=err,
           timing_ok=int(min(setup,hold,*icg)>=0 and err==0))


def incoming(tag,c,n):
    text=(work/tag/f'{c}.{n}.data').read_text()
    wins=text.split('WINDOW ')[1:]
    assert len(wins)==6
    for block in wins:
        cycles,early,late,slew=block.splitlines()[0].split()
        banner,paths=block.split('DATA\n')
        setup,hold=slacks(banner)
        by={'min':{},'max':{}}
        for path in paths.split('Startpoint: ')[1:]:
            key=path.split()[0]
            mode=first(path,r'^Path Type: (\w+)')
            by[mode][key]=float(first(path,r' +([-.0-9]+) +slack '))
        assert len(by['min'])==len(by['max'])==64
        h=min(by['min'].values())
        a=min(by['max'].values())
        err=banner.count('(VIOLATED)')
        append('inputs',build=tag,corner=c,load_fF=5,cycles=cycles,min_ns=early,max_ns=late,
               slew_min_ns=.005,slew_max_ns=slew,data_setup_ns=a,data_hold_ns=h,
               latest_data_ns=a+float(late),setup_ns=setup,hold_ns=hold,violations=err,
               timing_ok=int(min(setup,hold,a,h)>=0 and err==0))


def check_meter(d,tag):
    name,p=tag.split('_')
    p=int(p)
    cyc=p*3*32
    n=0 if name=='quiet' else 828
    expected=f'METER,{name},{p},{cyc},{n},{n*16}'
    assert expected in (d/f'{tag}.log').read_text()
    assert expected in (work/'rtl'/f'{tag}.log').read_text()
    if name=='random':
        trace=(d/f'{p}.late').read_text()
        assert expected in trace and int(first(trace,r'^SERIAL,(\d+)'))>=cyc*2
    return dict(build=d.name,mode=name,period=p,cycles=cyc,words=n,
                raw_bits=n*64,payload_bits=n*64*136//138)


def activity(d,key):
    info=check_meter(d,key)
    h,b=(d/(key+'.vcd')).read_bytes().split(b'$enddefinitions $end')
    times=re.findall(rb'^#(\d+)',b,re.M)
    assert int(times[-1])-int(times[0])==info['cycles']*2000
    clk=re.search(rb'^\$var wire 1 (\S+) clk ',h,re.M)[1]
    gates=set(re.findall(rb'^\$var wire 1 (\S+) ECK ',h,re.M))
    sinks=Counter(re.findall(rb'^\$var wire 1 (\S+) CK ',h,re.M))
    rises=Counter(re.findall(rb'^1(\S+)$',b.split(b'$end\n',1)[1],re.M))
    assert sum(sinks[k] for k in gates)==60
    assert all(rises[g]==info['words'] for g in gates)
    assert rises[clk]==info['cycles']
    tx=re.search(rb'^\$var wire 4 (\S+) tx_data ',h,re.M)[1]
    values=[int(x,2) for x in re.findall(rb'^b(\w+) '+re.escape(tx)+rb'$',b,re.M)]
    append('activity',**info,clk_rises=rises[clk],clock_gates=len(gates),
           held_rises=sum(rises[g]*sinks[g] for g in gates),
           output_flips=sum((a^v).bit_count() for a,v in zip(values,values[1:])),
           late_replay=int(info['mode']=='random'))


def power(d,c):
    text=(d/f'{c}.5.rpt').read_text()
    ok=all(row['timing_ok'] for row in tables['timing'] if row['build']==d.name and row['load_fF']==5)
    for section in text.split('ACTIVITY ')[1:]:
        key=section.splitlines()[0]
        info=check_meter(d,key)
        if c=='tt':
            activity(d,key)
        assert int(first(section,r'^unannotated +(\d+)'))==0
        pi,ps,pl,pt=[float(x)*1e3 for x in first(section,r'^Total +(.+)').split()[:4]]
        if info['mode']=='quiet':
            idle=pt
        m=info['cycles']*2
        n=info['raw_bits']
        append('power',**info,corner=c,load_fF=5,pins=first(section,r'^vcd +(\d+)'),
               internal_mW=pi,switching_mW=ps,leakage_mW=pl,total_mW=pt,
               incremental_pJ_raw_bit=(pt-idle)*m/n if n else '',
               total_pJ_raw_bit=pt*m/n if n else '',
               incremental_pJ_bit=(pt-idle)*m/info['payload_bits'] if n else '',all_corners_ok=int(ok))


def bank(d):
    s=(d/'ss_opt.v').read_text()
    gates=set(re.findall(r'^ ICGX4H7R (\w+)',s,re.M))
    dffs=set(re.findall(r'^ DFFQX\w+ (\w+) \([^;]*\.Q\(held\[',s,re.M))
    assert len(dffs)==60 and len(gates)==60//int(d.name[1:])
    for part in (d/'bank.log').read_text().split('ACTIVITY ')[1:]:
        info=check_meter(d,part.splitlines()[0])
        def row(group):
            vals=[float(l.split()[3])*1e3 for l in part.splitlines() if l.split() and l.split()[-1] in group]
            assert len(vals)==len(group)
            return sum(vals)
        ff=row(dffs)
        cg=row(gates)
        if info['mode']=='quiet':
            idle=ff+cg
        w=info['words']
        delta=(ff+cg-idle)*info['cycles']*2
        append('capture',build=d.name,corner='tt',mode=info['mode'],period=info['period'],
               ff_mW=ff,icg_mW=cg,total_mW=ff+cg,additional_pJ_per_60=delta/w if w else '',
               scaled_pJ_per_64=delta/w*64/60 if w else '')


def run():
    for tag in builds:
        for c in corners:
            for load in (2,5,10):
                timing(tag,c,load)
            for n in (1,15):
                incoming(tag,c,n)
        d=work/tag
        for c in corners:
            power(d,c)
        bank(d)
    for name in ['rtl']+builds:
        s=(work/name/'stress.log').read_text()
        cycles,count,n,verified=first(s,r'^STRESS,(.*)').split(',')
        append('stress',build=name,cycles=cycles,requests=count,accepted=n,serial_checks=verified)
    save()


if __name__=='__main__':
    run()
