"""Replay all finite descriptors for one node at both selected direct designs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import io
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def task(row):
    m,g,n,P,span,T=map(int,(row['model_B'],row['groups'],1 if row['model_B']=='8' else 4,
                            row['period'],row['activation_slots'],row['trios']))
    name=row['projection']
    phase=('qkv','out','gate_up','down','head').index(name)%3
    # The head can exceed the 12-bit counter limit of the older RTL.
    log=subprocess.check_output(['vvp','rtl','+mode=cycle',f'+phase={phase}',
                  f'+trios={T}',f'+span={span}',f'+period={P}'],
                  cwd=f'b{n}/repaired',text=True,timeout=300)
    assert f'PASS,cycle,{32*T},{32*span},{128*T},1' in log
    return dict(model_B=m,groups=g,banks=n,projection=name,period=P,phase=phase,
                slots=span,trios=T,read_words=32*T,fill_words=32*span,
                vectors_checked=3*128*T,done_pulses=1)


def run():
    for banks in (1,4):
        subprocess.run(['iverilog','-g2012','-DRTL','-s','test',f'-Ptest.NB={banks}',
                        '-o','rtl',HERE/'tb.sv',HERE/'reader.v',
                        HERE.parents[1]/'activation/storage/memory.sv'],
                       cwd=f'b{banks}/repaired',check=True)
    with (HERE.parent/'route/projections.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['positions']=='1' and r['period']=='196'
              and (r['model_B'],r['groups']) in (('8','8'),('14','14'))]
    with ThreadPoolExecutor(max_workers=3) as worker:
        data=list(worker.map(task,rows))
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
    if '--save' in sys.argv:
        (HERE/'finite.csv').write_text(buf.getvalue())
    else:
        assert buf.getvalue()==(HERE/'finite.csv').read_text()
    print(len(data),'finite one-group descriptors passed')


if __name__=='__main__':
    run()
