"""Evaluate every SRAM control at the table knots up to the observed slew."""
from pathlib import Path
import sys
import hashlib
import csv
import tarfile
from collect import save

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'activation/storage/controller/limits'))
import limits


def run(archives):
    archive=archives/(limits.NAME+'.tar.gz')
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==limits.ASSETS[limits.CONFIG]
    # Expand the external parser's in-memory input grid to the full table.
    # Use only the 50–150 ps memory-clock subset when taking bounds.
    limits.SLEW.update({8:(0,),200:(3,),400:(4,)})
    ref={}
    with tarfile.open(archive) as t:
        raw=t.extractfile(limits.NAME+'/doc/'+limits.NAME+'.ds').read().decode()
        for key,corner in [('tt','tt1p2v25cctyp'),('ss','ss1p08v125ccmax'),('ff','ff1p32vm40ccmin')]:
            lib=t.extractfile(limits.NAME+'/lib/'+limits.NAME+'_'+corner+'.lib').read().decode()
            ref[key]=[r for r in limits.tables(lib,raw,corner) if 50<=r['clk_slew_ps']<=150]
    links=[]
    for build in ('','driven_'):
        with (HERE/(build+'timing.csv')).open() as f:
            rows=[r for r in csv.DictReader(f) if r['case']=='base']
        for r in rows:
            for port,kinds in [('addr',['addr']),('ceb',['ceb_read','ceb_write']),('gweb',['gweb'])]:
                slew=float(r[port+'_slew_ns'])
                ceiling=next((s for s in sorted(limits.SLEW) if s>=slew*1000),400)
                records=[x for x in ref[r['corner']] if x['input_slew_ps']<=ceiling]
                setup,hold=[max(x[k+'_'+edge+'_ns'] for x in records for k in kinds)
                            for edge in ('setup','hold')]
                early=float(r[port+'_early_ns'])
                late=float(r[port+'_late_ns'])
                a,b=6-.05-setup-late,early-hold-.02
                links.append(dict(build=build[:-1] or 'plain',banks=r['banks'],corner=r['corner'],
                                  pin=port,observed_slew_ns=slew,ceil_slew_ps=ceiling,setup_ns=setup,
                                  hold_ns=hold,early_margin_ns=round(b,7),late_margin_ns=round(a,7),
                                  within_grid=int(slew<=.4),pass_screen=int(min(a,b)>=0 and slew<=.4)))
    save('pins.csv',links)


if __name__=='__main__':
    run(Path(sys.argv[1]))
