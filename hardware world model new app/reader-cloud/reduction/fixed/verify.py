"""Run fixed framing through serializer, faults and nine-engine integration."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from prepare import path, HERE, MODES, build


def report(name, rows):
    data = io.StringIO(newline='')
    writer = csv.DictWriter(data,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    dest = HERE/(name+'.csv')
    if '--save' in sys.argv:
        dest.write_text(data.getvalue())
    else:
        assert dest.read_text() == data.getvalue(), name
    print(f'{name}: {len(rows)} rows',flush=True)


def sim(*args):
    return subprocess.check_output(['vvp',*args],timeout=60,text=True).splitlines()


def endpoint(key):
    mode, period = key
    lines = sim('serial', f'+mode={mode}', f'+period={period}')
    warm = mode=='quiet'
    count = 12 if warm else 24
    assert f'PASS mode={mode} words={136*count} frames={count} commits={count}' in lines
    bits = 0 if warm else 12*136*128
    cycles = 12*period
    assert f'WINDOW mode={mode} period={period} cycles={cycles} payload_bits={bits} escapes=0' in lines
    return dict(mode=mode,period=period,window_cycles=cycles,payload_bits=bits,
                payload_Gbps=round(bits/(2*cycles),6),checked_including_warmup=count)


def faults():
    counts = {'mask':1,'wire':137,'rom':136}
    for ext, count in counts.items():
        src = Path('maskwalk.'+ext).read_text().splitlines()[:count]
        Path('case.'+ext).write_text('\n'.join(src)+'\n')
    lines = sim('faultcheck')
    assert 'PASS,faults' in lines
    keys = 'case pos1 bit1 pos2 bit2 words changed commits reject_edge'.split()
    return [dict(zip(keys,line.split(',')[1:])) for line in lines if line.startswith('FAULT,')]


def containment(job):
    phase, inject = job
    lines = sim('sim','+mode=maskwalk',f'+phase={phase}','+period=196',
                '+w0=0','+w1=0','+w2=0','+w3=0',f'+inject={inject}')
    assert f'BLOCKED,{inject},0,0' in lines
    abort, = [v.split(',') for v in lines if v.startswith('ABORT,')]
    assert int(abort[3])==inject-1
    tx0 = 25000+phase*2000
    trailer = tx0+(138*inject-1)*2000
    return dict(phase=phase,frame=inject,trailer_tx_ps=trailer,
                bridge_abort_ps=int(abort[2]),committed_before_failure=int(abort[3]),
                pack_words=0,hop_words=0)


def integration(job):
    mode, phase, period, release = job
    # No per-image decision. Phase determines the same delay for every ROM.
    dwell = release-(175,174,175)[phase] if release else 0
    rows = path.decode((mode,phase,period), (dwell,)*4)
    for r in rows:
        # The common decoder counts all extra TX words above its 411-word base.
        # Exactly three of those words here are mandatory XOR trailers.
        assert r.pop('escapes')==3 and r['slip_ps']==0
        assert r['tx_last_ps']-r['tx_ps']==413*2000
        assert r['ring_in_slot']==(release or (175,174,175)[phase])
        r['release']=release
        r['approved_ps']=r['tx_last_ps']+8000  # checked in integrated.sv
        assert r['approved_ps'] < min(r[f'lane{i}_ps'] for i in range(9))
    return rows


def run():
    def compile(top, name, *sources):
        subprocess.run(['iverilog','-g2012','-DPIPELINE','-DPREFIX','-s',top,'-o',name,
                        HERE/'reader.v',*sources],check=True,timeout=60)
    compile('tb','serial',HERE/'tb.sv',path.BASE/'digital/front.sv')
    compile('faults','faultcheck',HERE/'faults.sv')
    compile('path','sim',HERE/'integrated.sv',*(path.BASE/p for p in path.SOURCES[1:]))
    serial_modes = MODES+('limits',)
    report('masks',[r for mode in serial_modes for r in build(mode)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        report('faults',faults())
        serial = [(m,p) for m in serial_modes for p in (138,196)]+[('quiet',138)]
        report('serial',list(pool.map(endpoint,serial)))
        report('containment',list(pool.map(containment,[(ph,j) for ph in range(3) for j in (1,2,3)])))
        jobs = [(m,ph,p,d) for m in MODES for ph in range(3)
                for p,d in ((138,0),(196,0),(196,196),(196,280))]
        report('timing',[r for run in pool.map(integration,jobs) for r in run])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        run()
