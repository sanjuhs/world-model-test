"""Revalidate public ROM release in memory. Persist only derived numerical maxima."""
import hashlib
import csv
import io
import re
from pathlib import Path
import subprocess
import tarfile

src=Path(__file__).resolve().parent
rom=src.parents[1]/'reader-prototype/rom'
name='ics55_ecos_rom_2048x64_m8_b1'

def retrieve():
    url=re.search(r'https://github.com/openecos-projects/ics55_ecos_rom/releases/tag/rom-v1-[a-f0-9]+',(rom/'README.md').read_text())[0]
    data=subprocess.check_output(['curl','-fsSL','--retry','2',url.replace('/tag/','/download/')+'/'+name+'.tar.gz'])
    digest=re.search('DIGEST = "([a-f0-9]+)"',(rom/'rom.py').read_text())[1]
    assert hashlib.sha256(data).hexdigest()==digest
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as tar, (rom/'corners.csv').open() as f:
        for row in csv.DictReader(f):
            member=f"{name}/lib/{name}_{row['corner'].lower()}.lib"
            yield row,tar.extractfile(member).read().decode('ascii')

def largest(block,arcs,n):
    values=[]
    for arc in arcs:
        match=re.search(r'\b'+arc+r'\s*\(\S+\)\s*\{\s*values\((.*?)\);',block,re.S)
        assert match,arc
        table=list(map(float,re.findall(r'[-+]?\d+\.\d+',match[1])))
        assert len(table)==n
        values+=table
    return max(values)


def limits(row,s):
    assert 'index_1("0.008, 0.05, 0.1, 0.2, 0.4")' in s
    assert 'index_2("0.005, 0.02, 0.05, 0.1, 0.3")' in s
    q=s.split('pin(Q[63:0])')[1].split('timing()')[1]
    assert 'when : "!CEB & !MARE"' in q and 'related_pin : "CLK"' in q
    clk=s.split('pin(CLK)')[1]
    constraint=['rise_constraint','fall_constraint']
    assert float(row['min_cycle_ns'])==largest(clk.split('timing_type : minimum_period;')[1],['rise_constraint'],5)
    vals=dict(**row,max_Q_ns=largest(q,['cell_rise','cell_fall'],25),
        max_slew_ns=largest(q,['rise_transition','fall_transition'],25),
        pulse_ns=largest(clk.split('timing_type : min_pulse_width;')[1],constraint,5),
        clk_fF=round(1e3*float(re.search(r'\bcapacitance : ([.\d]+)',clk)[1]),5))
    for pin in ['A[10:0]','CEB']:
        group=s.split('pin('+pin+')')[1].split('pin(')[0]
        for test in ['setup','hold']:
            data=group.split('timing_type : '+test+'_rising;')[1]
            vals[pin.split('[')[0]+'_'+test+'_ns']=largest(data,constraint,25)
    return vals


if __name__=='__main__':
    rows=[limits(r,s) for r,s in retrieve()]
    assert len(rows)==8
    with (src/'limits.csv').open('w',newline='') as f:
        b=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        b.writeheader()
        b.writerows(rows)
