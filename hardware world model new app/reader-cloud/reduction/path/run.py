"""Exercise the reader, activation path, nine engines, packer and a ring hop."""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE / 'activation'))
from generate import generate

MODES = ('random', 'quantized', 'mixed', 'escapes')
SOURCES = ('digital/reader.v', 'bridge-eco/bridge.v',
           'activation/storage/controller/feeder.v', 'activation/storage/controller/group.v',
           'activation/storage/controller/ring.v', 'activation/share.v', 'stream/stream.v',
           'reduction/fold/fold.v', 'reduction/packer/packer.v', 'reduction/hop/hop.v')


def signed(x, width):
    sign = 1 << (width-1)
    return ((x+sign) & (2*sign-1))-sign


def reference(words, acts):
    """Decode the physical ROM in integer units of 2^-24. No RTL exponent path."""
    for frame in range(4):
        for stripe in range(3):
            lane = words[stripe::3]
            for pos in range(3):
                for row in range(8):
                    total = 0
                    for block in range(8*frame, 8*frame+8):
                        raw = (lane[17*block] >> (16*row)) & 65535
                        scale, = struct.unpack('<e', raw.to_bytes(2, 'little'))
                        units = scale * 2**24
                        assert units.is_integer()
                        dot = 0
                        for t in range(16):
                            w = lane[17*block+1+t] >> (16*row)
                            x = acts[16*block+t] >> (32*pos)
                            dot += sum(signed(w >> (4*j), 4)*signed(x >> (8*j), 8)
                                       for j in range(4))
                        total += int(units)*dot
                    assert -(1 << 59) <= total < (1 << 59)
                    yield total


def prepare(mode):
    src = 'random' if mode.startswith('force') else mode
    generate(src)  # Only use the generated source words, ignore *.expected.
    acts = [int(x,16) for x in Path('shared.act').read_text().split()]
    rom = [int(x,16) for x in Path(src+'.rom').read_text().split()]
    if src != mode:
        # Control the exact number of escape markers per trio. Only modify weights.
        mask = sum(1 << (4*i) for i in range(2,16))
        marker = sum(((0x2ca5 >> (i-2)) & 1) << (4*i) for i in range(2,16))
        for n in range(4):
            remaining = int(mode[5:])
            for i in range(408*n,408*(n+1)):
                assert rom[i] & mask != marker
                if remaining and (i//3)%17:
                    rom[i] = (rom[i] & ~mask) | marker
                    remaining -= 1
            assert not remaining
        Path(mode+'.rom').write_text(''.join(f'{w:032x}\n' for w in rom))
    assert len(rom) == 1632 and len(acts) == 512
    with open('packed.mem', 'w') as f:
        for j in range(0, 512, 4):
            group = sum(acts[j+i] << (96*i) for i in range(4))
            for i in range(3):
                print(f'{(group>>(128*i))&((1<<128)-1):032x}', file=f)
    gold = list(reference(rom, acts))
    peer = [0]*72 + gold[:-72]  # known signed addend, not a second group
    merged = [a+b for a,b in zip(gold, peer)]
    for ext, data in (('gold',gold), ('peer',peer), ('sum',merged)):
        assert len(data) == 288
        Path(mode+'.'+ext).write_text(''.join(f'{n&((1<<65)-1):017x}\n' for n in data))


def simulate(mode, phase, period, waits=(0,0,0,0)):
    args = ['vvp', 'sim', f'+mode={mode}', f'+phase={phase}', f'+period={period}']
    args.extend(f'+w{i}={n}' for i,n in enumerate(waits))
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    if p.returncode or not ('PASS,' in p.stdout or 'REJECT,' in p.stdout):
        raise RuntimeError(f'{args}\n{p.stdout}')
    return [line.split(',') for line in p.stdout.splitlines() if ',' in line]


def decode(key, waits=(0,0,0,0)):
    mode, phase, period = key
    lines = simulate(*key, waits=waits)
    assert ['PASS',mode,str(phase),str(period),'288'] in lines, (key, lines[-5:])
    starts, ends = {}, {}
    for name,*args in lines:
        if name == 'LANE':
            n,k,row,t = map(int,args)
            (starts if row==0 else ends)[n,k] = t
    assert len(starts) == len(ends) == 36
    caps = {int(n):tuple(map(int,fields)) for tag,n,*fields in lines if tag=='CAPTURE'}
    ports = {(name,int(n),int(r)):int(t) for name,n,r,t,*_ in lines if name in ('RING','NEXT')}
    assert len(caps) == 4 and len(ports) == 16
    rows = []
    for n in range(4):
        tx, last_tx, capture, wait = caps[n]
        # Slot zero is the slow rising edge immediately preceding the TX launch.
        zero = tx-(tx-2000)%6000
        first = [starts[n,k] for k in range(9)]
        last = [ends[n,k] for k in range(9)]
        assert capture == min(first) and wait == waits[n]
        assert all(b-a == 42000 for a,b in zip(first,last))
        assert all((t-zero)%6000==0 for t in first)
        assert max(first)-capture <= 12000
        ring, following = ports['RING',n,0], ports['NEXT',n,0]
        assert ring == capture+(11+wait)*6000 and following == ring+6000
        assert ports['RING',n,71] == ring+71*6000
        assert ports['NEXT',n,71] == following+71*6000
        limit = min(114, (caps[n+1][2]-capture)//6000-82) if n<3 else 114
        assert wait <= limit
        rows.append(dict(mode=mode,phase=phase,period=period,trio=n,
                    tx_ps=tx,slot0_ps=zero,tx_last_ps=last_tx,
                    escapes=(last_tx-tx)//2000+1-411,
                    slip_ps=tx-caps[0][0]-period*6000*n if period else 0,
                    **{f'lane{k}_ps':t for k,t in enumerate(first)},last_capture_ps=max(last),
                    skew=(max(first)-capture)//6000,first_capture_slot=(capture-zero)//6000,
                    ring_in_ps=ring,ring_in_slot=(ring-zero)//6000,next_in_ps=following,
                    dwell=wait,max_dwell=limit))
    return rows


def aligned(key, rows, extra):
    waits = tuple(196+extra-r['ring_in_slot'] for r in rows)
    if any(w<0 or w>r['max_dwell'] for w,r in zip(waits,rows)):
        return []
    result = decode(key, waits)
    for r,b in zip(result,rows):
        assert r['ring_in_slot'] == 196+extra
        assert r['ring_in_ps'] == b['slot0_ps']+(196+extra)*6000
    return result


def boundary(period, dwell, fault):
    lines = simulate('random',0,period,(dwell,)*4)
    if fault:
        assert ['REJECT',str(fault),str(1004000+(fault-1)*137*6000)] in lines, lines[-5:]
    else:
        assert ['PASS','random','0',str(period),'288'] in lines
    return dict(period=period,dwell=dwell,result='rejected' if fault else 'accepted',
                rejected_at_trio=fault-1 if fault else '')


def save(name, rows):
    f = io.StringIO(newline='')
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if '--save' in sys.argv:
        (HERE/name).write_text(f.getvalue())
    else:
        assert (HERE/name).read_text() == f.getvalue(), name


def run():
    subprocess.run(['iverilog','-g2012','-DPIPELINE','-DPREFIX','-s','path',
                    '-o','sim',str(HERE/'path.sv'),*(str(BASE/p) for p in SOURCES)],check=True)
    modes = MODES+tuple('force'+str(x) for x in range(63,70))
    for mode in modes:
        prepare(mode)
    keys = [(mode,phase,period) for mode in modes for phase in range(3)
            for period in ((0,196) if mode in MODES else (196,))]
    with ThreadPoolExecutor(max_workers=4) as pool:
        base = list(pool.map(decode,keys))
        jobs = [(k,r,d) for k,r in zip(keys,base) if k[2] for d in (0,84)]
        delayed = list(pool.map(lambda args: aligned(*args),jobs))
        guards = list(pool.map(lambda args: boundary(*args),
                               [(0,55,0),(0,56,2),(196,114,0),(196,115,1)]))
    rows = [r for runs in (base,delayed) for trial in runs for r in trial]
    # Distinguish the zero-wait control and a scheduled release needing zero wait.
    for trials, offset in [(base,0), (delayed,None)]:
        for j,trial in enumerate(trials):
            for r in trial:
                r['release'] = 196+jobs[j][2] if offset is None else 0
    save('timing.csv',rows)
    save('guards.csv',guards)
    print(len(rows)//4,'full timing replays,',len(rows)*72,
          'fold, pack and hop values each, plus four boundary tests')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        run()
