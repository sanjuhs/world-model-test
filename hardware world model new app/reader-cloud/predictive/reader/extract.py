"""Per-endpoint gate checks, clock-aware TT energy and three-corner timing."""
from pathlib import Path
import csv,hashlib,re,sys
from collections import defaultdict

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from system import save
CORNERS=('TT','SS','FF')
BUILDS=('tx','txbuf','base','parity','both')
RX=('base','parity','both')
PAYLOAD=136*128*12


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def take(pattern,text):
    return re.search(pattern,text,re.M)[1]


def slack(text):
    return [float(take(r'^worst slack '+t+r' +([-0-9.]+)',text)) for t in ('max','min')]


def bridge(root):
    for c in CORNERS:
        for test in (root/'bridge'/(c+'.bridge')).read_text().split('CASE ')[1:]:
            low,high=map(int,test.splitlines()[0].split())
            setup,hold=slack(test)
            errors=test.count('(VIOLATED)')
            yield dict(corner=c,min_slew_ps=low,max_slew_ps=high,setup_ps=setup,hold_ps=hold,
                       violations=errors,passed=int(min(setup,hold)>=0 and not errors))


def timing(root,build,cap,corner,inputs):
    tx=build.startswith('tx')
    log=(root/build/f'{corner}.{cap}.rpt').read_text()
    front,tail=log.split('\nRULES\n')
    checks,tail=tail.split('\nPORTS\n')
    out,tail=tail.split('\nGATES\n')
    en,tail=tail.split('\nINPUTS\n')
    src,report=tail.split('CRITICAL\n')
    _,*traces=report.split('ACTIVITY ')
    area=int(take(r'^Design area (\d+)',front))
    missing=int(take(r'^Found (\d+) unannotated drivers',front))
    assert missing==len(re.findall(r'^ clkload\d+/Y$',front,re.M))
    assert 'Found 0 partially unannotated drivers' in front
    setup,hold=slack(front)
    errors=checks.count('(VIOLATED)')
    count=int(take(r'^COUNT (\d+)',en))
    enable=[float(v) for v in re.findall(r'/ENA .*? +([-0-9.]+) \((?:MET|VIOLATED)\)',en)]
    assert len(enable)==2*count
    ports=[s.split() for s in out.splitlines() if s.endswith(' (out)')]
    assert len(ports)==2*(128 if tx else 131)
    low,high=[fn(float(p[2]) for p in ports) for fn in (min,max)]
    fast,slow=[fn(float(p[0]) for p in ports) for fn in (min,max)]
    nominal=int(tx or (low>=200 and high<=1050 and fast>=25 and slow<=250))
    wide=int(tx or (low>=200 and high<=1050 and fast>=10 and slow<=300))
    sta=int(min([setup,hold]+enable)>=0 and not errors)
    if src.strip():
        caps=defaultdict(list)
        for line in src.splitlines():
            if line.endswith(' (in)'):
                vals=line.split()
                pin=vals[-2]
                caps[int(pin.split('[')[1][:-1])].append(float(vals[0]))
        assert len(caps)==128 and all(len(a)==2 for a in caps.values())
        for k in range(1 if tx else 4):
            data=[max(a) for idx,a in caps.items() if tx or idx%4==k]
            inputs.append(dict(build=build,corner=corner,signal='in_data' if tx else 'wire_data',
                              phase=None if tx else k,pins=len(data),
                              max_fF=max(data),mean_fF=sum(data)/len(data),sum_fF=sum(data)))
    return dict(build=build,corner=corner,load_fF=cap,area_um2=area,
                missing_rc=missing,setup_ps=setup,hold_ps=hold,rule_violations=errors,
                clock_gates=count,min_enable_margin_ps=min(enable) if count else None,
                arrival_min_ps=low,arrival_max_ps=high,slew_min_ps=fast,slew_max_ps=slow,
                sta_ok=sta,nominal_boundary_ok=sta*nominal,wide_boundary_ok=sta*wide),traces


def energy(traces,build,cap,accepted):
    assert len(traces)==6
    idle={}
    for trace in traces:
        mode,per=trace.splitlines()[0].split('_')
        period=int(per)
        assert int(take(r'^unannotated +(\d+)',trace))==0
        pins=int(take(r'^vcd +(\d+)',trace))
        a,b,c,p=[float(x)*1000 for x in take(r'^Total +(.+)',trace).split()[:4]]
        assert abs(a+b+c-p)<.00002
        cycles=12*period
        if mode=='quiet':
            idle[period]=p
        active=mode!='quiet'
        yield dict(build=build,corner='TT',load_fF=cap,mode=mode,period=period,cycles=cycles,
                   payload_bits=PAYLOAD if active else 0,internal_mW=a,switching_mW=b,
                   leakage_mW=c,total_mW=p,incremental_pJ_bit=(p-idle[period])*2*cycles/PAYLOAD if active else None,
                   total_pJ_bit=p*2*cycles/PAYLOAD if active else None,pins=pins,
                   unannotated=0,all_corners_ok=int(accepted))


def checks(root):
    audit=[]
    cases=[]
    controls=[]
    for name in ('base','parity','both','txbuf'):
        folder=root/('check_'+name)
        tx='txbuf' if name=='txbuf' else 'tx'
        rx='both' if name=='txbuf' else name
        for row in read(folder/'audit.csv'):
            audit.append(dict(tx=tx,rx=rx,**row))
        logs=(folder/'faults.log').read_text()
        assert 'PASS,faults' in logs
        faults=[s for s in logs.splitlines() if s.startswith('FAULT,')]
        assert len(faults)==430
        controls.append(faults)
    assert all(f==controls[0] for f in controls)
    for line in controls[0]:
        _,mode,a,b,c,d,count,wrong,commit,error=line.split(',')
        cases.append(dict(mode=mode,beat1=a,bit1=b,beat2=c,bit2=d,delivered=count,
                          wrong_words=wrong,commits=commit,first_error=error))
    return audit,cases


def collect(root):
    b=list(bridge(root))
    assert len(b)==9 and all(r['passed'] for r in b if r['max_slew_ps']==300)
    sta,power,caps,digests=[],[],[],[]
    for name in BUILDS:
        layout=root/name
        digests.append(dict(build=name,top='tx' if name.startswith('tx') else 'rx',
            mapped_sha256=hashlib.sha256((layout/'mapped.v').read_bytes()).hexdigest(),
            gates_sha256=hashlib.sha256((layout/'gates.v').read_bytes()).hexdigest()))
        for cap in ((2,5,20,45,100) if name.startswith('tx') else (20,30,45,100)):
            results=[timing(root,name,cap,c,caps) for c in CORNERS]
            sta.extend(r for r,_ in results)
            valid=all(row['wide_boundary_ok'] for row,_ in results)
            power.extend(energy(results[0][1],name,cap,valid))
    rows,errors=checks(root)
    for filename,data in [('timing',sta),('power',power),('inputs',caps),('bridge',b),
                          ('audit',rows),('faults',errors),('netlists',digests)]:
        save(HERE/(filename+'.csv'),data)
        print(filename,len(data))


if __name__=='__main__':
    collect(Path(sys.argv[1]))
