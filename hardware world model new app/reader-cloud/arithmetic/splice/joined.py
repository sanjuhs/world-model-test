"""Replay the same two 55 nm group assemblies after swapping only the engine."""
import argparse
import csv
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/'reduction'/'splice'
sys.path.insert(0,str(BASE))
import replay as harness


def inventory(blocks):
    current=list(harness.inventory(blocks))
    with (BASE/'netlists.csv').open() as f:
        old={r['block']:r['sha256'] for r in csv.DictReader(f)}
    changed=[r['block'] for r in current if r['sha256']!=old[r['block']]]
    assert changed==['engine'],changed
    engine=(blocks/'engine.v').read_text()
    assert 'take_driver (.A(take_internal)' in engine
    assert engine.count(' ADDFX1H7R ')==832 and engine.count(' ADDHX1H7R ')==96
    return current


def run(block_dir,engine,jobs,save,wide):
    inventory_table='wide_netlists' if wide else 'netlists'
    block_dir=block_dir.resolve()
    engine=engine.resolve()
    # Keep the original harness's RTL, stimuli and verdicts. Route its
    # output table writer only to this directory, never to the reference.
    harness.HERE=HERE
    with tempfile.TemporaryDirectory() as temp:
        work=Path(temp)
        blocks=work/'blocks'
        blocks.mkdir()
        for name in (*harness.SHARED,*harness.RX.values()):
            path=blocks/(name+'.v')
            path.symlink_to(engine if name=='engine' else block_dir/path.name)
        current=inventory(blocks)
        if not save:
            harness.report(inventory_table,current,False)
        previous=Path.cwd()
        os.chdir(work)
        try:
            harness.compile_blocks(blocks)
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                list(pool.map(harness.simulate,harness.trials()))
            harness.compare(save and not wide)
            for table in ('timing.csv','faults.csv'):
                assert (HERE/table).read_bytes()==(BASE/table).read_bytes(),table
            if save:
                harness.report(inventory_table,current,True)
        finally:
            os.chdir(previous)
    print('All clean and failure event records match the tap16 baseline.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('blocks',type=Path)
    parser.add_argument('engine',type=Path)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--save',action='store_true')
    parser.add_argument('--wide',action='store_true')
    args=parser.parse_args()
    run(args.blocks,args.engine,args.jobs,args.save,args.wide)
