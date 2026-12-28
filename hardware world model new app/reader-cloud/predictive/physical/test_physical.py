"""Check the saved RVT screens, including discarded load points, without a PDK."""
import math,csv
from pathlib import Path
src=Path(__file__).resolve().parent
def read(name,count):
    with (src/(name+'.csv')).open() as f:
        rows=list(csv.DictReader(f))
    assert count==len(rows)
    return rows
def pick(rows,**keys):
    r,=[r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
    return r
for prefix,n,m,a,b in [('',48,243,69,12),('local_',9,42,48,3)]:
    t=read(prefix+'timing',n)
    ports=read(prefix+'ports',m)
    pins=read(prefix+'inputs',a)
    repair=read(prefix+'repairs',b)
    for r in t:
        rows=[p for p in ports if all(p[k]==r[k] for k in ('top','corner','load_fF','input_slew_ps'))]
        assert sum(int(p['width']) for p in rows)==dict(bridge=391,stream=38,fold=68,packer=69)[r['top']]
        assert max(float(p['slew_max_ps']) for p in rows)==float(r['output_slew_ps'])
        sta=min(float(r['setup_ps']),float(r['hold_ps']))>=0 and int(r['rule_violations'])==0
        assert int(r['sta_ok'])==sta
        assert int(r['screen_ok'])==(sta and float(r['output_slew_ps'])<=320)
        if prefix=='local_' or (r['top']=='stream' and r['load_fF']=='10'):
            assert int(r['screen_ok'])==1
    for corner in ('TT','SS','FF'):
        for top in {p['top'] for p in pins}:
            group=[p for p in pins if p['corner']==corner and p['top']==top]
            assert sum(int(p['width']) for p in group)==dict(bridge=132,stream=165,fold=38,packer=558)[top]
    if prefix:
        for top in ('fold','packer'):
            step=pick(repair,top=top)
            assert float(step['first_hold_ps'])<0<float(step['final_hold_ps'])
    else:
        for top,corner,load,slew in [('packer','FF',50,250),('fold','FF',50,300),
                ('stream','SS',20,300),('packer','SS',100,300),('packer','SS',100,250)]:
            assert pick(t,top=top,corner=corner,load_fF=load,input_slew_ps=slew)['screen_ok']=='0'
links=read('handoff',132)
for row in links:
    pin,load,r,c,L,tau=map(float,(row[k] for k in ('sink_fF','load_fF','kohm_um','fF_um','run_um','moment_ps')))
    assert abs(pin+c*L-load)<1e-5
    assert abs(tau-r*L*(pin+c*L/2))<1e-4
    ok=min(float(row[k]) for k in ('source_early_margin_ps','late_margin_ps','slew_margin_ps'))>=0
    assert ok==int(row['fits_estimate'])
    assert ok==(row['profile']=='short' or row['driver']=='stream')
assert sum(int(row['fits_estimate']) for row in links)==96
print('PASS four blocks, 57 timing screens, 285 port and 117 input summaries, 132 wire projections')
