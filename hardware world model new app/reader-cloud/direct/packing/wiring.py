"""Conservative peak loads and simple uniform-line first moments."""
import csv,math
from pathlib import Path
src=Path(__file__).resolve().parent
def read(path):
    with (src/path).open() as f:
        return list(csv.DictReader(f))
fold=read('../../reduction/join/timing.csv')
lines=read('../../reduction/hop/leads.csv')
pack=read('timing.csv')
windows=read('window.csv')
rows=[]
for r in read('sinks.csv'):
    path,c=r['interface'],r['corner']
    pin=float(r['peak_fF'])
    points=fold if path=='fold_to_packer' else pack
    a,=[e for e in points if e['corner']==c and e['load_fF']=='100' and
        (e['build']=='driver' or e.get('budget_ns')=='2.5')]
    w,=[e for e in windows if e['interface']==path and e['corner']==c and
        e['max_input_ns']=='2.5' and e['max_slew_ns']=='0.6']
    assert all(float(w[k])>0 for k in ('setup_ns','hold_ns'))
    for line in lines:
        if line['corner']!=c or line['load_fF']!='100':
            continue
        length=(100-pin)/float(line['fF_per_um'])
        moment=length*float(line['ohm_per_um'])*(pin+(100-pin)/2)*1e-6
        late=float(a['max_arrival_ns'])+moment
        slew=math.hypot(float(a['max_slew_ns']),math.log(7/3)*moment)
        ok=(float(a['min_arrival_ns'])>=.2 and late<=2.5 and float(a['min_slew_ns'])>=.05
            and slew<=.6 and int(a['timing_ok'])==1)
        rows.append(dict(corner=c,interface=path,layer=line['layer'],load_fF=100,peak_sink_fF=pin,
            max_run_um=round(length,3),line_moment_ns=round(moment,6),late_ns=round(late,6),
            slew_ns=round(slew,6),inside=int(ok)))
with (src/'wiring.csv').open('w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
