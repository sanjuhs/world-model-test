"""Verify the original traces, extra local layouts and targeted event probes."""
import csv,hashlib,os,sys,tempfile
from pathlib import Path
from count import TOPS,WAVES,checks,traces,saved
from deltas import clock,observed

HERE=Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def collect(directory,asap,routes):
    netlists=[]
    edges=[]
    outcomes=[]
    pulses=[]
    variations=[]
    baseline={}
    witness=clock(directory/'replays/packer/random.vcd')
    for build,folder in [('mapped','replays'),('routed','routed'),('local','local')]:
        for top in TOPS:
            if build=='local' and top=='stream':
                continue
            sample=directory/folder/top
            if build=='mapped':
                net=asap/'net'/top/'mapped.v'
            elif build=='routed':
                net=routes/top/'gates.v'
            else:
                net=routes/top/'local'/'gates.v'
            info,=read(sample/'input.csv')
            assert info['top']==top and int(info['bytes'])==net.stat().st_size
            assert info['sha256']==hashlib.sha256(net.read_bytes()).hexdigest()
            rows=list(checks(top,sample))
            reference=directory/'replays'/top
            assert rows==read(reference/'checks.csv')
            outcomes.extend(dict(build=build,**r) for r in rows)
            mismatch=0
            for r in traces(top,net,sample):
                tag=(top,r['mode'])
                if build=='mapped':
                    baseline[tag]=r
                equal=r==baseline[tag]
                expected=build!='mapped' and tag==('packer','random')
                assert equal!=expected,(build,tag)
                if not equal:
                    mismatch+=1
                    assert int(r['gated_ff_rises'])==34496
                    assert set(k for k in r if r[k]!=baseline[tag][k])=={
                           'gated_ff_rises','all_ff_rises','ff_edges_sha256'}
                edges.append(dict(build=build,**r,matches_mapped=int(equal)))
            netlists.append(dict(build=build,**info,checks=len(rows),waves=len(WAVES[top]),vcd_mismatches=mismatch))
            if top=='packer' and build!='mapped':
                events=observed(sample,witness)
                raw=clock(sample/'random.vcd')
                discrepancies=[k for k in events if events[k]!=raw[k]]
                assert discrepancies==['_11379_leaf2']
                diagnostic=read(sample/'diagnostic.csv')
                for row in diagnostic:
                    assert int(row['time_ps']) in events[row['gate']]
                    pulses.append(dict(build=build,**row))
                study=directory/('race' if build=='routed' else 'local_race')
                for row in read(study/'variations.csv'):
                    if row['mode']=='routed':
                        row['mode']='raw'
                    variations.append(dict(build=build,**row))
    return {'netlists':netlists,'edges':edges,'checks':outcomes,'pulses':pulses,'variations':variations}


if __name__=='__main__':
    tables=collect(Path(sys.argv[1]),Path(os.environ['ASAP']),Path(os.environ['ROUTES']))
    with tempfile.TemporaryDirectory() as tmp:
        for tag,data in tables.items():
            filename=tag+'.csv'
            dest=(HERE if '--save' in sys.argv else Path(tmp))/filename
            saved(dest,data)
            if dest.read_bytes()!=(HERE/filename).read_bytes():
                raise ValueError(filename+' differs from archived results')
            print(tag,len(data))
