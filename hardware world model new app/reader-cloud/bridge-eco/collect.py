"""Read only the compact numerical outputs. Keep gate and PDK files external."""
from pathlib import Path
import re
import sys
import csv

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"stream"))
from bridge_report import read


def save(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:format(x,'.11g') if isinstance(x,float) else x for k,x in r.items()})


def write_power(first, second):
    choices=[('registered',first), ('registered_ss',first/'ss_repair'),
             ('counter',second), ('retimed',second/'ss_repair')]
    rows = [r for label, folder in choices for r in read(label,folder)]
    assert len(rows)==36
    save('bridge.csv',rows)


if __name__=='__main__':
    write_power(*map(Path,sys.argv[1:3]))


def write_margin(folder):
    rows=[]
    for probe in sorted(folder.glob("*.probe")):
        tag,value=probe.stem.split("-")
        phase=int(value) if tag=="phase" else 1000
        extra=int(value) if tag=="pressure" else 0
        text=probe.read_text()
        setup=float(re.search(r"worst slack max\s+([-0-9.]+)",text)[1])*1000
        hold=float(re.search(r"worst slack min\s+([-0-9.]+)",text)[1])*1000
        rows.append(dict(phase_ps=phase,input_min_ps=200-extra,input_max_ps=850+extra,
                         setup_ps=setup,hold_ps=hold,pass_sta=int(min(setup,hold)>=0)))
    assert len(rows)==14
    save("margin.csv",sorted(rows,key=lambda r:(r['input_max_ps'],r['phase_ps'])))


if __name__=='__main__':
    write_margin(Path(sys.argv[2])/'ss_repair')
