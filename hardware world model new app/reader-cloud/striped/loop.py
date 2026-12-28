"""Recompute packed files, run HDL loopback and compare the saved numeric results."""
import sys,subprocess,tempfile,itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from stripe_order import ROOT,HERE,streams,save,rows
from offset import preload

def run():
    with tempfile.TemporaryDirectory(prefix='striped-') as name:
        root=Path(name)
        subprocess.run([sys.executable,'-B',ROOT/'reduction/fixed/prepare.py'],cwd=root,
                       stdout=subprocess.DEVNULL,check=True)
        for mode,words in streams():
            (root/(mode+'.line')).write_text(''.join(f'{x:032x}\n' for x in words))
            with (root/(mode+'.packed')).open('w') as f:
                for r in preload(words):
                    assert len(r) in (104,105)
                    for x in r:f.write(f'{x:016x}\n')
                    if len(r)==104:f.write('0000000000000000\n')
        subprocess.run(['iverilog','-g2012','-s','group','-o','sim',HERE/'group.sv',HERE/'gear/gear.v',
                        ROOT/'digital/front.sv',ROOT/'reduction/fixed/reader.v'],check=True,cwd=root)
        def test(c):
            mode,p,ps,flip=c
            s=subprocess.check_output(['vvp','sim',f'+mode={mode}',f'+p={p}',f'+delay={ps}',
                f'+flip={flip}'],cwd=root,text=True)
            assert s.startswith('OK,'),s
            row=s.splitlines()[0].split(',')[1:]
            return dict(zip(('pattern','period','return_ps','injected','reads64','peak_reads','checked_beats',
                             'verified_words','commits','error'),row,strict=True))
        cases=list(itertools.product(('random','quantized'),(138,163,196),(200,12500,25000),(0,)))
        cases.extend((mode,163,25000,1) for mode in ('random','quantized'))
        with ThreadPoolExecutor(3) as t:
            return list(t.map(test,cases))
if __name__=='__main__':
    result=run()
    if '--save' in sys.argv:save(HERE/'loop.csv',result)
    else:assert rows(HERE/'loop.csv')==result
    print('PASS',len(result),'staggered 32-lane RTL replays')
