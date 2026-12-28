"""Issue four full trios at the new intervals in the integrated fixed-frame RTL."""
from pathlib import Path
import tempfile,subprocess,os,csv,io,sys
from concurrent.futures import ThreadPoolExecutor
src=Path(__file__).resolve().parent
fixed=src.parent/'reduction/fixed'
sys.path.insert(0,str(fixed))
from prepare import path,build
from compact import specialize,generate

def trial(job):
    mode,phase,period=job
    # Shortest position, longest wait in a 28-hop chain, stress up
    # to the actual 72-slot packer limit, and a final unstalled vector.
    zero=(175,174,175)[phase]
    base=196-zero
    limit=min(period-82,114)
    waits=(base,base+27,limit,base)
    rows=path.decode(job,waits)
    for i,r in enumerate(rows):
        assert r['slip_ps']==0 and r['escapes']==3
        assert r['ring_in_slot']==zero+waits[i]
        assert r['first_capture_slot']==zero-11
        assert r['tx_last_ps']+8000<r['lane0_ps']
    return dict(mode=mode,switch_at=2 if mode=='maskwalk' else 0,phase=phase,period=period,release=196,
        first_capture_slot=zero-11,zero_dwell_slot=zero,base_wait=base,
        chain_wait=base+27,chain_slot=rows[1]['ring_in_slot'],
        max_wait=limit,latest_slot=rows[2]['ring_in_slot'],
        setup_spare_cycles=limit-base-27,max_skew=max(r['skew'] for r in rows),
        checked_scalars=288)

def run():
    specialize(fixed)
    subprocess.run(['iverilog','-g2012','-DPIPELINE','-DPREFIX','-s','path','-o','sim',
        fixed/'reader.v','integration.sv',path.BASE/'activation/storage/compact/compact.v',*(path.BASE/p for p in path.SOURCES[1:] if not p.endswith(('feeder.v','group.v')))],check=True)
    modes=['quantized','maskwalk']
    for mode in modes:
        build(mode)
        generate(path,mode,2 if mode=='maskwalk' else 0)
    jobs=[(mode,phase,p) for p in (138,150,160,163,180,196)
          for mode in modes for phase in (0,1,2)]
    with ThreadPoolExecutor(max_workers=4) as workers:
        rows=list(workers.map(trial,jobs))
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    dest=src/'slots.csv'
    if '--save' in sys.argv:dest.write_text(out.getvalue())
    else:assert dest.read_text()==out.getvalue()
    print('PASS integrated RTL',len(rows),'runs',288*len(rows),'checked scalars at each stage')

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as work:
        os.chdir(work)
        run()
