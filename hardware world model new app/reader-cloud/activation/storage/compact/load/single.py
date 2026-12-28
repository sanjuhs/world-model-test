"""One-bank memory wire estimate against the repaired early-input layout."""
import argparse
import io
import os
from pathlib import Path
import re
import sys
import tarfile
import tempfile
from hashlib import sha256

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'controller' / 'loads'))
import loads as ref
from loads import check, render


def inputs(base):
    text=(base/'ports.def').read_text()
    check('DIEAREA ( 0 0 ) ( 196000 196000 )' in text and
          'UNITS DISTANCE MICRONS 1000' in text, 'layout dimensions')
    coords = re.findall(r' - q\[(\d+)\] \+ NET .*?\n.*?\n.*?\n\s+\+ PLACED \( (\d+) (\d+) ',text)
    xy={int(i):(int(x)/1000, int(y)/1000) for i,x,y in coords}
    caps={k:{} for k in ['min','max']}
    text=(base/'ports.log').read_text()
    check('Found 7 unannotated drivers.' in text and text.count(' clkload')==7
          and 'Found 0 partially unannotated drivers.' in text,'clock dummy outputs')
    for line in text.splitlines():
        if line.startswith('Path Type: '):
            key=line.split()[-1]
        elif '] (in)' in line:
            i=int(line.split('q[')[1].split(']')[0])
            caps[key][i]=max(round(float(line.split()[0])*1000,5),caps[key].get(i,0))
    check(set(xy)==set(caps['min'])==set(caps['max'])==set(range(128)), 'complete ports')
    return xy,[max(caps['min'][i],caps['max'][i]) for i in range(128)]


def model(folder, pdk, corner, base):
    xy,caps=inputs(base)
    name=ref.NAME
    blob=(folder/(name+'.tar.gz')).read_bytes()
    check(sha256(blob).hexdigest()==ref.ASSETS[ref.CONFIG], 'macro digest')
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:
        def load(part):
            return t.extractfile(name+'/'+part).read().decode()
        tag=ref.CORNERS[corner]
        lib=load(f'lib/{name}_{tag}.lib')
        ref.read_view(lib,ref.extract(folder,ref.CONFIG),tag,load('doc/'+name+'.ds'))
        width,depth,pins=ref.geometry(load('lef/'+name+'.lef'))
    table=ref.lookup(lib)
    c3,r3=ref.wire(pdk,3)
    c4,r4=ref.wire(pdk,4)
    c5,r5=ref.wire(pdk,5)
    check(c3==c4 and r3==r4==r5,'metal consistency')
    rows=[]
    for scenario in ('left','right','detour'):
        stress=scenario=='detour'
        fac=1.25 if stress else 1.
        rc=(c3,c3,r3) if stress else (c5,c4,r4)
        lengths=[]
        for i in range(128):
            x,y=xy[i]
            u,v=pins[i]
            dx=(196-x if scenario=='right' else x)+ref.GAP+v
            dy=abs(y-(98-width/2+u))
            lengths.append((dx*fac,dy*fac))
        row=ref.evaluate(corner,scenario,caps,lengths,rc,table)
        # Ref.evaluate uses the eleven-bank group size for reporting only.
        row['outside_grid'] -= row['ports']-len(caps)
        row['ports']=len(caps)
        check(row['outside_grid']==0,'unsupported load')
        rows.append(row)
    return rows,caps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    pdk = Path(os.environ['PDK']).resolve()
    screen = Path(os.environ['SCREEN']).resolve()
    check((screen/'screen.sdc').read_bytes()==(HERE.parent/'compact.sdc').read_bytes(),'constraints')
    data={}
    with tempfile.TemporaryDirectory() as tmp:
        for c in ref.CORNERS:
            base=Path(tmp)/c
            base.mkdir()
            ref.run_sta(c,pdk,screen,base,'ports.tcl',{})
            data[c]=model(args.archives,pdk,c,base)
    ports=[dict(port=i, **{c+'_fF':data[c][1][i] for c in data}) for i in range(128)]
    rows=[r for c in data for r in data[c][0]]
    check(len(rows)==9 and all(r['max_arrival_ns'] < 3.35 and r['max_slew_ns'] < .25
                                for r in rows),'nominal envelope')
    for filename, entries in [('ports.csv',ports),('loads.csv',rows)]:
        file=HERE/filename
        if args.check:
            check(file.read_text()==render(entries),'stale '+filename)
        else:
            file.write_text(render(entries))
        print('Verified',filename,len(entries),'rows')


if __name__=='__main__':
    main()
