"""First-moment estimate for each X bit and one representative take source."""
import csv
import math
import os
from pathlib import Path
import re
import sys

src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'replay'))
from count import saved


def select(path,**fields):
    with path.open() as f:
        row,=[r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in fields.items())]
    return row


def trial():
    phys=src.parent/'physical'
    text=(Path(os.environ['ASAP'])/'setRC.tcl').read_text()
    for corner in ['TT','SS','FF']:
        for port in ['x','x_take']:
            if port=='x':
                driver=select(src/'ports.csv',profile='linked',corner=corner,port='x')
                sink=select(phys/'inputs.csv',top='stream',corner=corner,port='x')
                early,late,slew=100,3900,300
            else:
                driver=select(phys/'ports.csv',top='stream',corner=corner,load_fF=10,port='x_take')
                sink=select(src/'inputs.csv',profile='linked',corner=corner,port='take')
                early,late,slew=200,4100,150
            assert float(driver['slew_min_ps'])>=10
            cap=float(sink['peak_fF'])
            total=float(driver['pin_load_fF'])
            assert total>cap
            for layer in ['M4','M7']:
                match=re.search(r'set_layer_rc -layer '+layer+r' -resistance (\S+) -capacitance (\S+)',text)
                r,c=map(float,match.groups())
                length=(total-cap)/c
                tau=length*r*(total+cap)/2
                received=math.hypot(float(driver['slew_max_ps']),math.log(9)*tau)
                margins=(float(driver['min_ps'])-early,late-tau-float(driver['max_ps']),slew-received)
                yield dict(corner=corner,source=port,layer=layer,load_fF=total,sink_fF=cap,
                          run_um=round(length,4),delay_ps=round(tau,4),slew_ps=round(received,4),
                          early_margin_ps=round(margins[0],4),late_margin_ps=round(margins[1],4),
                          slew_margin_ps=round(margins[2],4),fits=int(min(margins)>=0))


if __name__=='__main__':
    saved(src/'links.csv',list(trial()))
