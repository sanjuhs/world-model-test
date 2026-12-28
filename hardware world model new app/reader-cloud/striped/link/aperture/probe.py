"""Check the receiver input arrival limits on the existing, unchanged database."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv, hashlib, os, re, subprocess, sys, tempfile
D=Path(__file__).resolve().parent
RX=D.parents[2]/'predictive'/'reader'
sys.path.insert(0,str(RX))
from extract import slack
EARLY=(130,140,150,180,210,225,250,260,270)
LATE=(500,515,525,550)
SLEW=(5,19,34,50,100)
CORNERS=('TT','SS','FF')

def rows(file):
    with file.open() as f: return list(csv.DictReader(f))

def save(file,data):
    with file.open('w') as f:
        out=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
        out.writeheader()
        out.writerows(data)

def tcl():
    def seq(numbers):return '{'+' '.join(map(str,numbers))+'}'
    s=(RX/'guard.tcl').read_text()
    edits={'foreach late {335 400 430 480 500} {':
           'foreach early '+seq(EARLY)+' {\nforeach late '+seq(LATE)+' {',
           '        set_input_delay -clock core -max':
           '        set_input_delay -clock core -min [expr {$early+500*($i%4)}] $pin\n        set_input_delay -clock core -max',
           'CASE $late $slew':'CASE $early $late $slew','\nexit':'\n}\nexit'}
    for before,after in edits.items():
        assert s.count(before)==1
        s=s.replace(before,after)
    assert 'foreach slew '+seq(SLEW) in s
    return s

def run(corner):
    directory=Path(os.environ['BOTH']).resolve()
    ref,=[r for r in rows(RX/'netlists.csv') if r['build']=='both']
    for file in ('gates','mapped'):
        assert hashlib.sha256((directory/(file+'.v')).read_bytes()).hexdigest()==ref[file+'_sha256']
    assert (directory/'block.sdc').read_bytes()==(RX/'block.sdc').read_bytes()
    with tempfile.TemporaryDirectory(prefix='aperture-') as tmp:
        for f in ('block.sdc','opt.odb'):(Path(tmp)/f).symlink_to(directory/f)
        (Path(tmp)/'probe.tcl').write_text(tcl())
        p=subprocess.run([os.environ.get('OR_BIN','openroad'),'-threads','1','-no_init','-exit','probe.tcl'],
            cwd=tmp,env=dict(os.environ,TOP='rx',CORNER=corner),stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,timeout=180)
        if p.returncode:raise RuntimeError(p.stdout[-900:])
    for chunk in p.stdout.split('CASE ')[1:]:
        sta,pins=chunk.split('ROUTE')
        early,late,slew=map(int,sta.splitlines()[0].split())
        setup,hold=slack(sta)
        delays={kind:float(x) for kind,x in re.findall(
            r'_delay/(setup|hold) group core[^()]*\([^()]*\) +[^\n]*? +([-0-9.]+) \((?:MET|VIOLATED)\)',pins)}
        assert set(delays)=={'hold','setup'}
        errors=sta.count('(VIOLATED)')
        yield dict(corner=corner,earliest_ps=early,latest_ps=late,input_slew_ps=slew,setup_ps=setup,
                   hold_ps=hold,input_setup_ps=delays['setup'],input_hold_ps=delays['hold'],
                   violations=errors,passed=int(not errors and min(setup,hold,*delays.values())>=0))

if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        data=[r for group in pool.map(lambda x:list(run(x)),CORNERS) for r in group]
    assert len(data)==len(CORNERS)*len(EARLY)*len(LATE)*len(SLEW)
    save(D/'sta.csv',data)
    print(len(data),'OpenROAD cases',sum(r['passed'] for r in data),'passed')
