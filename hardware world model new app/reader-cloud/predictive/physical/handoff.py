"""Try spending the loaded-pin capacitance on real wire instead of a lump."""
import csv,math,re,os
from pathlib import Path
base=Path(__file__).resolve().parent
def read(name):
    with (base/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def one(rows,**q):
    r,=[x for x in rows if all(x[k]==str(v) for k,v in q.items())]
    return r
rc=(Path(os.environ['ASAP'])/'setRC.tcl').read_text()
layers={}
for layer in ['M4','M7']:
    r,c=re.search(r'set_layer_rc -layer '+layer+r' -resistance (\S+) -capacitance (\S+)',rc).groups()
    layers[layer]=float(r),float(c)   # kohm/um and fF/um

# Source, receiver, pin mapping, number of sinks and receiving aperture in ps.
cases=[
    ('bridge','stream',[('staged','rx_data',3),('valid','rx_valid',3),
                        ('start','rx_start',3),('abort','rx_error',9)],100,1500,10,300),
    ('stream','fold',[('out_exp','in_exp',1),('out_value','in_value',1),
                      ('out_valid','in_valid',1),('commit','in_commit',1),('fault','in_fault',1)],100,2000,5,300),
    ('fold','packer',[('out_value','in_word',1),('out_valid','in_valid',1)],200,2500,10,250)]
regular={'bridge':100,'stream':10,'fold':100,'packer':75}
short={'bridge':45,'stream':10,'fold':30,'packer':30}
rows=[]
for profile,loads in [('lumped',regular),('short',short)]:
    out=read('ports')
    inp=read('inputs')
    if profile=='short':
        out=[p for p in out if p['top']=='stream']+read('local_ports')
        inp=[p for p in inp if p['top']=='stream']+read('local_inputs')
    for driver,sink,portmap,early,late,lo,hi in cases:
        for a,b,n in portmap:
            for corner in ('TT','SS','FF'):
                p=one(out,top=driver,corner=corner,load_fF=loads[driver],port=a)
                cap=n*float(one(inp,top=sink,corner=corner,port=b)['peak_fF'])
                total=float(p['pin_load_fF'])
                assert cap<total
                early_pin=float(p['min_ps'])
                slow_pin=float(p['max_ps'])
                slew=float(p['slew_max_ps'])
                fast=float(p['slew_min_ps'])
                latest=2600 if a=='commit' else late
                assert early_pin>=early and slow_pin<=latest and fast>=lo and slew<=hi
                for layer,(r,c) in layers.items():
                    length=(total-cap)/c
                    # Elmore line first moment and 10-90% slew sensitivity.
                    tau=length*r*(cap+(total-cap)/2)
                    dest_slew=math.hypot(slew,math.log(9)*tau)
                    slack=latest-slow_pin-tau
                    delta=hi-dest_slew
                    rows.append(dict(profile=profile,corner=corner,driver=driver,port=a,sink=sink,
                        fanout=n,layer=layer,kohm_um=r,fF_um=c,load_fF=total,sink_fF=cap,
                        run_um=length,moment_ps=tau,source_early_margin_ps=early_pin-early,
                        received_late_ps=slow_pin+tau,received_slew_ps=dest_slew,
                        late_margin_ps=slack,slew_margin_ps=delta,
                        fits_estimate=int(min(slack,delta)>=0)))
with (base/'handoff.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows({k:round(v,9) if isinstance(v,float) else v for k,v in row.items()} for row in rows)
for profile in ['lumped','short']:
    for layer in layers:
        for driver in ['bridge','stream','fold']:
            samples=[a for a in rows if (a['profile'],a['layer'],a['driver'])==(profile,layer,driver)]
            print(profile,layer,driver,'failures',sum(1-a['fits_estimate'] for a in samples),
                  'run',round(min(a['run_um'] for a in samples),1),round(max(a['run_um'] for a in samples),1),
                  'margin ps',*(round(min(a[field] for a in samples),2) for field in
                     ['source_early_margin_ps','late_margin_ps','slew_margin_ps']))
