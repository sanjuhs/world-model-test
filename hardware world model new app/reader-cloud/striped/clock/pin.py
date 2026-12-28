"""Extract the g15 clock pin load from a read-only gearbox scratch run."""
from pathlib import Path
import csv, os, subprocess, tempfile

HERE = Path(__file__).resolve().parent

def pin(c):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'pin.tcl').write_bytes((HERE/'pin.tcl').read_bytes())
        s = subprocess.check_output([os.environ.get('OR_BIN','openroad'),'-no_init','-exit','pin.tcl'],
                                    env=dict(os.environ,CORNER=c),cwd=tmp,text=True)
    vals = [1e3*float(x.split()[0]) for x in s.splitlines() if ' clk (in)' in x]
    assert len(vals)==2 and max(vals)>0
    return (c,round(min(vals),6),round(max(vals),6))

if __name__=='__main__':
    data = [pin(c) for c in ['tt','ss','ff']]
    with (HERE/'leaf.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(('corner','min_fF','max_fF'))
        writer.writerows(data)
