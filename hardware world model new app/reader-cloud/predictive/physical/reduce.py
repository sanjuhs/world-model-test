"""Archive corner screens, modeled receiving loads and all port ranges."""
from collections import defaultdict
import re,csv,sys
from pathlib import Path

BASE=Path(__file__).resolve().parent
TABLES={name:[] for name in ('timing','ports','inputs','repairs')}
BLOCKS=['bridge','stream','fold','packer']
def val(pattern,text):
    return re.search(pattern,text,re.M)[1]

def measure(top,d,local=False):
    def slack(t,side):
        return float(val(r'^worst slack '+side+r' +([-0-9.]+)',t))
    steps=[('placed_TT','route'),('repair_SS','fixSS'),('repair_FF','fixFF')]
    for name,log in (steps[-1:] if local else steps):
        text=(d/(log+'.log')).read_text()
        points=re.findall(r'^worst slack max +([-.0-9]+)\nworst slack min +([-.0-9]+)',text,re.M)
        TABLES['repairs'].append(dict(top=top,step=name,area_um2=val(r'^Design area (\d+) ',text),
            first_setup_ps=points[0][0],first_hold_ps=points[0][1],final_setup_ps=points[-1][0],final_hold_ps=points[-1][1]))
    for c in ['TT','SS','FF']:
        loads=[None,10,20,30] if top=='stream' else [None,50,75]
        for n in ([None] if local else loads):
            text=(d/(c+('' if n is None else f'.{n}')+'.report')).read_text()
            banner,*tests=text.split('WINDOW ')
            area=int(val(r'^Design area (\d+) ',banner))
            missing=int(val(r'^Found (\d+) unannotated drivers',banner))
            assert len(re.findall(r'^ clkload\d+/Y',banner,re.M))==missing
            assert len(tests)==(4 if top=='packer' and n is None and not local else 1)
            for j,t in enumerate(tests):
                load=n or (5 if top=='stream' else 100)
                if local: load=45 if top=='bridge' else 30
                header,rest=t.split('PATHS\n')
                setup,hold=slack(header,'max'),slack(header,'min')
                errors=header.count('(VIOLATED)')
                values=dict(top=top,corner=c,load_fF=load,input_slew_ps=int(t.splitlines()[0]))
                out,inputs=rest.split('OUTPUTS\n')[1].split('INPUTS\n')
                grouped=defaultdict(list)
                for line in out.splitlines():
                    if ' (out)' not in line:
                        continue
                    row=line.split()
                    name=row[-2].split('[')[0]
                    if top=='fold' and name=='out_value' and int(row[-2].split('[')[1][:-1])>=60:
                        name='alias'
                    # The bridge's slow edge occurs 1000 ps after its fast reference.
                    grouped[name].append((float(row[-4])-(1000 if top=='bridge' else 0),float(row[-6])))
                assert sum(map(len,grouped.values()))==2*dict(stream=38,bridge=391,fold=68,packer=69)[top]
                peak=max(max(s for _,s in z) for z in grouped.values())
                TABLES['timing'].append(dict(**values,area_um2=area,rc_missing=missing,setup_ps=setup,
                    hold_ps=hold,rule_violations=errors,output_slew_ps=peak,
                    sta_ok=int(min(setup,hold)>0 and errors==0),
                    screen_ok=int(min(setup,hold)>0 and errors==0 and peak<=320)))
                for pin,data in sorted(grouped.items()):
                    tmin=min(v[0] for v in data)
                    tmax=max(v[0] for v in data)
                    actual=load
                    if top=='fold' and pin not in ('out_value','out_valid'):actual=5
                    if top=='bridge' and pin=='abort' and not local:actual=2*load
                    TABLES['ports'].append(dict(**values,port=pin,width=len(data)//2,pin_load_fF=actual,
                        min_ps=round(tmin,5),max_ps=round(tmax,5),
                        slew_min_ps=min(v[1] for v in data),slew_max_ps=max(v[1] for v in data)))
                if j==0 and n is None:
                    pins={}
                    for line in inputs.splitlines():
                        if ' (in)' in line:
                            key=line.split()[-2]
                            pins[key]=max(pins.get(key,0.),float(line.split()[0]))
                    assert len(pins)==dict(bridge=132,stream=165,fold=38,packer=558)[top],(top,len(pins))
                    for name in sorted({k.split('[')[0] for k in pins}):
                        a=[cap for k,cap in pins.items() if k.split('[')[0]==name]
                        TABLES['inputs'].append(dict(top=top,corner=c,port=name,width=len(a),peak_fF=max(a)))

def save(dest,prefix=''):
    for table,rows in TABLES.items():
        with (dest/(prefix+table+'.csv')).open('w',newline='') as f:
            out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
        print(table,len(rows))
if __name__=='__main__':
    if sys.argv[1]=='--one':
        import os
        d=Path(sys.argv[2])
        measure(os.environ['TOP'],d)
        save(d)
        if os.environ['TOP']!='stream':
            for rows in TABLES.values():rows.clear()
            measure(os.environ['TOP'],d/'local',True)
            save(d/'local')
    else:
        for name in BLOCKS:
            measure(name,Path(sys.argv[1])/name)
        save(BASE)
        for rows in TABLES.values():rows.clear()
        for name in ('bridge','fold','packer'):
            measure(name,Path(sys.argv[1])/name/'local',True)
        save(BASE,'local_')
