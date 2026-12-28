"""Check the combined bridge, activation controller and fold handoffs."""
import csv,re,sys
from pathlib import Path

src=Path(__file__).resolve().parent
base=Path(sys.argv[1])/'PAIRRADIX'/'repaired'/'fix'/'output'/'setup'
best=base/'broad'
tables={k:[] for k in ['boundary','ports','sinks','paired','loaded']}
def get(s,p):
    return re.search(p,s,re.M).group(1)
def slack(s,mode):
    return float(get(s,rf'^worst slack {mode} +([-.0-9]+)'))
for c in ['tt','ss','ff']:
    for path,variant in [(base,'PAIRRADIX'),(best,'PAIRWIDE')]:
        for trial in (path/f'{c}.bound').read_text().split('LATE ')[1:]:
            late=float(trial.splitlines()[0])
            before,data=trial.split('INPUTS\n')
            section,outputs=data.split('OUTPUTS\n')
            h,s=[float(v) for v in re.findall(r' +([-.0-9]+) +slack ',section)]
            args=dict(variant=variant,corner=c,rx_max_ns=late)
            tables['boundary'].append(dict(**args,setup_ns=slack(before,'max'),hold_ns=slack(before,'min'),
                violations=before.count('(VIOLATED)'),rx_setup_ns=s,rx_hold_ns=h))
            if late==1.500:
                for name in ['x_take','out_value','out_exp','out_valid','commit','fault']:
                    pins=[r.split() for r in outputs.splitlines() if ' (out)' in r and name in r]
                    assert len(pins)==2*{'out_value':29,'out_exp':5}.get(name,1)
                    tables['ports'].append(dict(**args,port=name,pins=len(pins)//2,
                      min_arrival_ns=min(float(r[-4]) for r in pins),max_arrival_ns=max(float(r[-4]) for r in pins),
                      min_slew_ns=min(float(r[-6]) for r in pins),max_slew_ns=max(float(r[-6]) for r in pins)))
    pins={}
    for line in (best/'pins'/f'{c}.pins').read_text().splitlines():
        if ' (in)' in line:
            pin=line.split()[-2]
            pins[pin]=max(pins.get(pin,0),float(line.split()[0])*1000)
    assert len(pins)==131
    for name in ('rx_data','rx_error','rx_start','rx_valid'):
        n=9 if name=='rx_error' else 3
        group=[cap*n for pin,cap in pins.items() if pin.startswith(name)]
        tables['sinks'].append(dict(corner=c,port=name,pins=len(group),fanout=n,peak_sink_fF=round(max(group),4)))
    pre,*traces=(best/f'{c}.wide').read_text().split('ACTIVITY ')
    totals={}
    for a in traces:
        m=a.splitlines()[0]
        assert int(get(a,r'^unannotated +(\d+)'))==0
        totals[m]=float(get(a,r'^Total +(.+)').split()[3])*1000
    for m,total in totals.items():
        inc=(total-totals['quiet'])*1644/8192 if m!='quiet' else ''
        tables['loaded'].append(dict(variant='PAIRWIDE',method='vcd_clock',corner=c,activity=m,
            total_mW=f'{total:.10g}',increment_pJ_MAC=f'{inc:.11g}' if inc else '',
            setup_ns=slack(pre,'max'),hold_ns=slack(pre,'min')))
for match in re.findall(r'^PASS (\w+) cycles=(\d+) outputs=(\d+) fault=(\d+)',(best/'paired/paired.log').read_text(),re.M):
    m,n,out,fault=match
    tables['paired'].append(dict(variant='PAIRWIDE',mode=m,cycles=n,outputs=out,fault=fault))
for name,rows in tables.items():
    with (src/f'{name}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(name,len(rows))
