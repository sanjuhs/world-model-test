"""Replay the ICsprout55 block netlists and compare with independent RTL traces."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile

from adapt import HERE, build

BASE = HERE.parents[1]
FIXED = HERE.parent / 'fixed'
SHARED = ('tx73','loaded16','feeder','engine','fold','packer','hop')
RX = {'gates':'b16', 'linked':'hf16-102-24'}


@dataclass
class Trial:
    name: str
    mode: str
    phase: int
    period: int
    wait: int
    core: str = 'linked'
    data: int = 1050
    control: int = 1050
    stage: int = 1500
    inject: int = 0
    stale: bool = False

    def args(self):
        return ['vvp', self.core, f'+mode={self.mode}', f'+phase={self.phase}',
                f'+period={self.period}', f'+inject={self.inject}', f'+data={self.data}',
                f'+control={self.control}',f'+stage={self.stage}',
                *(f'+w{k}={self.wait}' for k in range(4))]


def trials():
    for ph, mode in enumerate(('escapes','mixed','maskwalk')):
        yield Trial(('try','mixed','maskwalk')[ph],mode,ph,196,(21,22,21)[ph],'gates',0,0,0)
    yield Trial('quantized','quantized',1,138,0,'gates',0,0,0)
    for ph in range(3):
        yield Trial(f'bad{ph}','maskwalk',ph,196,0,'gates',0,0,0,3)
        yield Trial(f'series{ph}','maskwalk',ph,196,21)
        yield Trial(f'corruption{ph}','maskwalk',ph,196,0,inject=ph+1)
    yield Trial('burst','quantized',1,138,0,data=920,control=920,stage=1750)
    yield Trial('spill','escapes',2,196,105,data=1100,control=1100,stage=1750)
    yield Trial('control','random',0,196,0,data=0,control=0,stage=0)
    yield Trial('intentional','maskwalk',0,196,21,data=2100,stale=True)


def report(name, rows, save):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path = HERE/(name+'.csv')
    if save:
        path.write_text(buffer.getvalue())
    elif path.read_text()!=buffer.getvalue():
        raise ValueError(f'{name} differs from archived run')
    print(name, len(rows), flush=True)


def inventory(blocks):
    for block in (*SHARED,*RX.values()):
        net = (blocks/(block+'.v')).read_bytes()
        cells = re.findall(rb'^ ([A-Z][A-Z0-9_]+H7R) ',net,re.M)
        assert cells
        yield dict(block=block,copies=9 if block in ('engine','fold') else 1,
                   cells=len(cells),gates=sum(c.startswith(b'ICG') for c in cells),
                   sha256=hashlib.sha256(net).hexdigest())


def compile_blocks(blocks):
    subprocess.run(['python3','-B',FIXED/'prepare.py'],check=True)
    for core,rx in RX.items():
        serial = core=='linked'
        source = Path('series.sv' if serial else 'bench.sv')
        source.write_text(build(serial))
        args = ['iverilog','-g2012','-Dfunctional','-s','path','-o',core,source]
        if serial:
            args.append(BASE/'digital/front.sv')
        args.extend(blocks/(b+'.v') for b in (*SHARED,rx))
        args.append(Path(os.environ['PDK'])/'ics55_LLSC_H7CR.v')
        subprocess.run(args,check=True,timeout=180)


def simulate(t):
    p = subprocess.run(t.args(),text=True,stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT,timeout=300)
    Path(t.name+'.log').write_text(p.stdout)
    if (p.returncode!=0)!=t.stale:
        raise RuntimeError(f'{t.name} exit {p.returncode}\n{p.stdout[-400:]}')
    print(t.name,'complete',flush=True)


def compare(save):
    with (FIXED/'timing.csv').open() as f:
        rtl = {(r['mode'],int(r['phase']),int(r['period']),int(r['trio'])):r
               for r in csv.DictReader(f) if r['release']=='0'}
    rows, faults = [], []
    for t in trials():
        text = Path(t.name+'.log').read_text()
        common = dict(test=t.name,rx=RX[t.core],mode=t.mode,phase=t.phase,period=t.period,
                      rx_data_ps=t.data,rx_control_ps=t.control,bridge_ps=t.stage)
        delta = 1350 if t.core=='linked' else 0
        if t.stale or t.inject:
            assert 'PASS,' not in text and 'RING,' not in text and 'LANE,' not in text
            if t.stale:
                lane,beat,stamp = re.search(r'staged mismatch lane=(\d+) beat=(\d+) time=(\d+)',text).groups()
                assert (lane,beat)==('0','0')
            else:
                frame,stamp,prior = re.search(r'ABORT,(\d+),(\d+),(\d+)',text).groups()
                assert int(frame)==t.inject and int(prior)==t.inject-1
                assert f'BLOCKED,{t.inject},0,0' in text
            faults.append(dict(**common,trailer=t.inject,status='oracle_mismatch' if t.stale else 'abort',
                               observed_ps=stamp))
            continue
        assert f'PASS,{t.mode},{t.phase},{t.period},288' in text
        events = [s.split(',') for s in text.splitlines()]
        for n in range(4):
            ref = rtl[t.mode,t.phase,t.period,n]
            def select(tag):
                return [list(map(int,ev[2:])) for ev in events if ev[0]==tag and int(ev[1])==n]
            (tx,last,capture,wait), = select('CAPTURE')
            (approved,delay), = select('APPROVE')
            assert tx==int(ref['tx_ps']) and last==int(ref['tx_last_ps'])
            assert wait==t.wait and approved==int(ref['approved_ps'])+delta
            assert approved-last==delay==8000+delta
            lanes = sorted(select('LANE'))
            assert lanes==[[k,j,int(ref[f'lane{k}_ps'])+delta+6000*j]
                           for k in range(9) for j in (0,7)]
            assert capture==min(d for _,_,d in lanes)
            ring = int(ref['ring_in_ps'])+delta+wait*6000
            for name, extra in [('RING',0), ('NEXT',6000)]:
                assert select(name)==[[j,ring+extra+j*6000] for j in (0,71)]
            zero = tx-(tx-2000-delta)%6000
            assert (ring-zero)%6000==0
            rows.append(dict(**common,trio=n,tx_ps=tx,slot0_ps=zero,approve_ps=approved,
                             first_capture_ps=capture,last_capture_ps=max(d for _,_,d in lanes),
                             dwell=wait,first_in_ps=ring,slot=(ring-zero)//6000,
                             last_next_ps=ring+72*6000,verified_scalars=72))
    report('timing',rows,save)
    report('faults',faults,save)


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('blocks',type=Path)
    arg.add_argument('--save',action='store_true')
    arg.add_argument('--jobs',type=int,default=4)
    args = arg.parse_args()
    root = args.blocks.resolve()
    report('netlists',list(inventory(root)),args.save)
    with tempfile.TemporaryDirectory() as temp:
        os.chdir(temp)
        compile_blocks(root)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(simulate,trials()))
        compare(args.save)
