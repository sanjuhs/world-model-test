"""How far could this 65-bit hop reach on a single Manhattan metal?"""
import csv
import math
import os
from pathlib import Path
import re
import sys

src=Path(__file__).resolve().parent
root=Path(sys.argv[1])/'s65'/'repaired'
tech=(Path(os.environ['PDK'])/'N551P6M_ecos.lef').read_text()
with (src/'timing.csv').open() as f:
    sta=[r for r in csv.DictReader(f) if r['build']=='split' and r['width']=='65']
rows=[]
pinrows=[]
for corner in ['tt','ss','ff']:
    caps={}
    for line in (root/f'{corner}.pins').read_text().splitlines():
        if ' (in)' in line:
            key=line.split()[-2]
            caps.setdefault(key,[]).append(float(line.split()[0])*1000)
    assert len(caps)==78 and all(len(c)==2 for c in caps.values())
    for pin,cap in sorted(caps.items()):
        pinrows.append(dict(corner=corner,pin=pin,early_fF=round(cap[0],4),late_fF=round(cap[1],4)))
    peak=max(map(max,caps.values()))
    for layer in ('MET5','MET4'):
        metal=tech.split('\nLAYER '+layer+'\n')[1].split('END '+layer)[0]
        def get(k):
            return float(re.search(r'\b'+k+r'\s+([\d.]+)',metal)[1])
        w=get('WIDTH')
        c_per_um=1000*(w*get('CPERSQDIST')+2*get('EDGECAPACITANCE'))
        r_per_um=get('RPERSQ')/w
        for load in (100,200):
            point,=[r for r in sta if r['corner']==corner and int(r['load_fF'])==load]
            length=(load-peak)/c_per_um
            moment=length*r_per_um*(peak+(load-peak)/2)*1e-6
            rows.append(dict(corner=corner,layer=layer,load_fF=load,peak_sink_fF=peak,
                fF_per_um=c_per_um,ohm_per_um=r_per_um,max_run_um=length,
                line_moment_ns=moment,late_ns=float(point['max_arrival_ns'])+moment,
                slew_ns=math.hypot(float(point['max_slew_ns']),math.log(7/3)*moment)))
for name,entries in [('leads',rows),('pins',pinrows)]:
    with (src/f'{name}.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=entries[0],lineterminator='\n')
        out.writeheader()
        for r in entries:
            out.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in r.items()})
