"""Screen wider activation edges with the same loaded gate database."""
import csv,os,sys,subprocess,tempfile
from pathlib import Path
from extract import chain,HERE

def run(engine):
    source=(HERE/'chain.sh').read_text()
    source=source.replace('src=$(CDPATH=\'\' cd "$(dirname "$0")" && pwd)','src="$SOURCE"')
    for ps in (300,360,400,500):
        with tempfile.TemporaryDirectory() as root:
            dst=Path(root)
            for f in ('opt.odb','stream.sdc','gates.v'):
                (dst/f).symlink_to((engine/f).resolve(strict=True))
            path=dst/'run.sh'
            text=source.replace('0.300 [get_ports x]',f'{ps/1000:.3f} [get_ports x]')
            assert text!=source or ps==300
            path.write_text(text)
            subprocess.run(['sh','run.sh'],cwd=dst,env={**os.environ,'SOURCE':str(HERE)},check=True,
                           stdout=subprocess.DEVNULL)
            for row in chain(dst,'wide'):
                row['max_x_slew_ps']=ps
                yield row

def read(path):
    with path.open() as fp:return list(csv.DictReader(fp))

def check():
    rows=read(HERE/'boundary.csv')
    assert len(rows)==48
    before=[r for r in read(HERE/'chain.csv') if r['variant']=='wide']
    now=[r for r in rows if r['max_x_slew_ps']=='300']
    for a,b in zip(before,now,strict=True):
        assert all(a[k]==b[k] or float(a[k])==float(b[k]) for k in a)
    active=[r for r in read(HERE.parents[1]/'activation/storage/issued/timing.csv')
            if r['build']=='early' and r['case']=='base']
    assert len(active)==3
    for driver in active:
        r,=[r for r in rows if r['corner']==driver['corner'] and
            float(r['rx_latest_ns'])==1.5 and int(r['max_x_slew_ps'])==400]
        assert float(driver['x_slew_ns'])*1000<float(r['max_x_slew_ps'])
        assert float(driver['x_late_ns'])<float(r['x_latest_ns'])
        assert r['passed']=='1'
    print('48 wider input timing checks, 3 matched 55 nm activation controllers')

if __name__=='__main__':
    if len(sys.argv)==2:
        data=list(run(Path(sys.argv[1])))
        with (HERE/'boundary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    check()
