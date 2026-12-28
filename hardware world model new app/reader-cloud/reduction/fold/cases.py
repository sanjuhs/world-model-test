"""Construct stream timing and independent 512-column integer result oracles."""
from pathlib import Path
import csv
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'stream'))
from vectors import replay, CASES

EXTRA = ('dense','abort_next','abort_commit','early','missing','invalid0','invalid31','range','empty_commit')
MODES = CASES + EXTRA


def signed(w, bits):
    return ((w + (1 << (bits-1))) & ((1 << bits)-1)) - (1 << (bits-1))


def expected_rows(trace):
    # Reconstruct from actual delivered, unescaped body words. This does not
    # consume any of the engine's expected scaled outputs.
    words = [r[5] for r in trace if r[4]]
    x = [r[8] for r in trace if r[10]]
    rows = []
    for f in range(sum(r[15] for r in trace)):
        sums = [0]*8
        for b in range(8):
            k = f*8 + b
            scales = words[17*k]
            for row in range(8):
                scale = (scales >> (16*row)) & 65535
                real = struct.unpack('<e',struct.pack('<H',scale))[0]
                unit = int(real * (1<<24))
                dot = 0
                for j in range(16):
                    weights = words[17*k + j + 1] >> (16*row)
                    activ = x[16*k+j]
                    dot += sum(signed(weights >> (4*i),4)*signed(activ >> (8*i),8)
                               for i in range(4))
                sums[row] += dot*unit
        rows.append(sums)
    return rows


def integrated(name):
    trace, bounds, _ = replay(name, True)
    gold = expected_rows(trace)
    signals = []
    prev = (0,0,0,0,0)
    for r in trace:
        signals.append((r[0],r[1],r[3],r[8],r[9],*prev))
        prev = r[11:16]
    for _ in range(20):
        signals.append((0,0,0,0,0,*prev))
        prev = (prev[0],0,0,0,0)
    return signals, gold, bounds[2]+2 if len(bounds)>2 else 0


def direct(name):
    # Back-to-back, 100% valid inputs. Include the maximum positive and
    # negative legal results, cancellation, subnormals and zero.
    signals, gold = [], []
    for frame in range(3):
        sums = [0]*8
        for i in range(64):
            row, block = i % 8, i // 8
            dots = [65536,-65024,65024*(-1)**block,1,0,65536,-65024,frame+block]
            raw = [0x7bff,0x7bff,0x7bff,1,0,0x3c00,0x0400,0x7442][row]
            dot = dots[row] if frame != 1 else signed(i*507-100,16)
            e, mant = divmod(raw,1024)
            value = dot*(mant + (1024 if e else 0))
            exp = max(e,1)
            val = struct.unpack('<e',struct.pack('<H',raw))[0]
            sums[row] += int(dot*val*(1<<24))
            signals.append([0,0,0,0,0,0,1,value & ((1<<29)-1),exp,int(i==63)])
        gold.append(sums)
    if name!='dense':
        # Damage the second frame. The first is already committed at t=63.
        t, field, bad = dict(abort_next=(64,5,1),abort_commit=(127,5,1),
            early=(78,9,1),missing=(127,9,0),invalid0=(69,8,0),invalid31=(76,8,31),
            range=(100,7,1<<27),empty_commit=(81,9,1))[name]
        signals[t][field] = bad
        if name=='empty_commit':
            signals[t][6] = 0
        gold=gold[:1]
    signals.extend([[0]*10 for _ in range(20)])
    return signals, gold, 0


def scenario(name):
    live = name in CASES
    events,gold,start = integrated(name) if live else direct(name)
    pending = {}
    fault = commits = pos = count = 0
    payload = []
    for t,event in enumerate(events):
        err,valid,value,exp,commit = event[5:]
        if err or commit != (valid and pos==63) or (valid and
                (exp not in range(1,31) or not -(1<<27) <= signed(value,29)<(1<<27))):
            fault = 1
        if not fault and valid:
            pos = (pos+1)%64
            if commit:
                for k,total in enumerate(gold[commits]):
                    assert -(1<<59)<=total<(1<<59)
                    pending[t+6+k]=total
                commits+=1
        ready=t in pending
        count+=ready
        payload.append((*event,fault,int(ready),int(ready and count%8==0),
                        pending.get(t,0) & ((1<<65)-1)))
    assert commits==len(gold) and count==8*commits
    assert bool(fault)==(name in ('bad_scale','stall3','abort') or (not live and name!='dense'))
    return payload, start, dict(mode=name,integrated=int(live),cycles=len(events),
                                commits=commits,outputs=count,fault=fault)


def vectors():
    summaries = []
    for mode in MODES:
        rows, start, stats = scenario(mode)
        summaries.append(stats)
        with open(mode+'.hex','w') as f:
            print(len(rows),stats['integrated'],start,file=f)
            for row in rows:
                print(' '.join(format(x,'x') for x in row),file=f)
    with open('cases.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summaries[0],lineterminator='\n')
        w.writeheader()
        w.writerows(summaries)


if __name__=='__main__':
    vectors()
