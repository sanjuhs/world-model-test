"""Summarize the two compensated receiver floorplans and common TX."""
from pathlib import Path
import csv, re, sys

base=Path(sys.argv[1])
src=Path(__file__).resolve().parent
tables={s:[] for s in ['timing','ports','guard','power','audit','faults','pair']}
def match(text,regex):
    return re.search(regex,text,re.M).group(1)
def slacks(text):
    return [float(match(text,rf'^worst slack {k} +([-.0-9]+)')) for k in ['max','min']]

def endpoint(build,corner):
    d=base/build
    key=dict(build=build,corner=corner)
    text,*tests=(d/f'{corner}.sta').read_text().split('GUARD ')
    before,other=text.split('\nRULES\n')
    rules,other=other.split('PORTS\n')
    report=other.split('CRITICAL\n')[0]
    pins=[line.split() for line in report.splitlines() if ' (out)' in line]
    assert len(pins)==(258 if build=='tx73' else 264)
    missing=int(match(before,r'^Found (\d+) unannotated drivers'))
    assert len(re.findall(r'^ clkload\d+/Y',before,re.M))==missing
    setup,hold=slacks(before)
    errors=rules.count('(VIOLATED)')
    tables['timing'].append(dict(**key,area_um2=match(before,r'^Design area (\d+) '),rc_unannotated=missing,
                                setup_ns=setup,hold_ns=hold,rule_violations=errors,
                                timing_ok=int(min(setup,hold)>=0 and not errors)))
    for name in sorted({p[-2].split('[')[0] for p in pins}):
        matching=[p for p in pins if p[-2].split('[')[0]==name]
        for lane in (['all',0,1,2,3] if name=='tx_data' else ['all']):
            ports=[p for p in matching if lane=='all' or int(p[-2].split('[')[1][:-1])%4==lane]
            tables['ports'].append(dict(**key,port=name,phase=lane,pins=len(ports)//2,
                min_arrival_ns=min(float(p[-4]) for p in ports),max_arrival_ns=max(float(p[-4]) for p in ports),
                min_slew_ns=min(float(p[-6]) for p in ports),max_slew_ns=max(float(p[-6]) for p in ports)))
    for test in tests:
        late,slew=test.splitlines()[0].split()
        setup,hold=slacks(test)
        h,s=[float(x) for x in re.findall(r' +([-.0-9]+) +slack ',test)]
        tables['guard'].append(dict(**key,first_phase_min_ns=.27,first_phase_max_ns=late,
                                   slew_ns=slew,setup_ns=setup,hold_ns=hold,input_setup_ns=s,input_hold_ns=h))
    before,*acts=(d/f'{corner}.power').read_text().split('ACTIVITY ')
    assert slacks(before)==slacks(text) and len(acts)==11
    for a in acts:
        mode,period=a.splitlines()[0].split('_')
        period=int(period)
        internal,sw,leak,total=[float(x)*1000 for x in match(a,r'^Total +(.+)').split()[:4]]
        cycles=period*12
        bits=0 if mode=='quiet' else 208896
        if not bits:
            idle=total
        tables['power'].append(dict(**key,mode=mode,period=period,cycles=cycles,payload_bits=bits,
            internal_mW=f'{internal:.10g}',switching_mW=f'{sw:.10g}',leakage_mW=f'{leak:.10g}',total_mW=f'{total:.10g}',
            incremental_pJ_bit=f'{(total-idle)*2*cycles/bits:.10g}' if bits else '',
            pins=match(a,r'^vcd +(\d+)'),unannotated=match(a,r'^unannotated +(\d+)')))

for build in ['tx73','rx89','rx96']:
    for corner in ['tt','ss','ff']:
        endpoint(build,corner)
    if build!='tx73':
        d=base/('run'+build)
        with (d/'audit.csv').open() as f:
            tables['audit'].extend(dict(build=build,**r) for r in csv.DictReader(f))
        faults=(d/'faults.log').read_text().splitlines()
        assert 'PASS,faults' in faults
        summaries={}
        for line in faults:
            if not line.startswith('FAULT,'):
                continue
            _,kind,*values=line.split(',')
            _,_,_,_,words,changes,accepted,cycle=map(int,values)
            r=summaries.setdefault(kind,dict(build=build,test=kind,cases=0,accepted=0,bad_commits=0,
                                            max_words_before_verdict=0,max_changed_words=0))
            r['cases']+=1
            r['accepted']+=accepted
            r['bad_commits']+=int(accepted and changes!=0)
            r['max_words_before_verdict']=max(words,r['max_words_before_verdict'])
            r['max_changed_words']=max(changes,r['max_changed_words'])
        tables['faults'].extend(summaries.values())
power={(r['build'],r['corner'],r['mode'],r['period']):float(r['total_mW']) for r in tables['power']}
for r in tables['power']:
    rx,c,m,p=[r[k] for k in ['build','corner','mode','period']]
    if rx=='tx73':
        continue
    n=r['payload_bits']
    cycles=r['cycles']
    tx=power['tx73',c,m,p]
    total=tx+power[rx,c,m,p]
    idle=power['tx73',c,'quiet',138]+power[rx,c,'quiet',138]
    tables['pair'].append(dict(rx=rx,corner=c,mode=m,period=p,payload_Gbps=f'{n/(2*cycles):.10g}',
        total_mW=f'{total:.10g}',full_pJ_bit=f'{total*2*cycles/n:.10g}' if n else '',
        incremental_pJ_bit=f'{(total-idle)*2*cycles/n:.10g}' if n else ''))
for name,rows in tables.items():
    with (src/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(name,len(rows))
