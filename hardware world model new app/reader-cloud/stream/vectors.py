"""Cycle-level producer and independent exact dot and binary16 oracle."""
from collections import deque
import csv
import sys
from pathlib import Path
import random
import struct

HERE = Path(__file__).resolve().parent
IDLE = (0, 0, 0, 0, 0)
CASES = ("random", "quantized", "quiet", "edge", "stall1", "stall2",
         "stall3", "abort", "bad_scale", "silent_flip")


def packed(xs, width):
    return sum((x & ((1 << width)-1)) << (i*width) for i, x in enumerate(xs))


def half(x):
    return int.from_bytes(struct.pack("<e", x), "little")


def signed(word, n, index):
    z = (word >> (n*index)) & ((1 << n)-1)
    return z - (1 << n) if z >> (n-1) else z


def reserved(word):
    return packed((word >> (4*i) for i in range(2,16)), 1) == 0x2ca5


def inputs(mode):
    tag = "quantized" if mode != "random" else "random"
    with (HERE.parents[1]/"experiments/data/slice_payloads.csv").open() as f:
        rows = [bytes(int(r[f"lane{i}"]) for i in range(8))
                for r in csv.DictReader(f) if r["traffic"] == tag]
    assert len(rows) == 1024
    rng = random.Random(505)
    beats = []
    for k in range(32):
        scales = [half(2**rng.uniform(-8, -3)) for _ in range(8)]
        if mode == "edge":
            scales = [0, 1, 0x03ff, 0x0400, 0x3800, 0x3c00, 0x7bff, 0x7bfe]
        if mode == "bad_scale" and k == 3:
            scales[4] = 0x7c00
        beats.append(packed(scales, 16))
        for j in range(16):
            n = 2*(16*k+j)
            w = int.from_bytes(rows[n]+rows[n+1], "little")
            if mode == "edge":
                w = packed([(-8, 7, -8, 7)[k % 4]]*32, 4)
                if k % 4 == 3 and j == 7:
                    for i in range(2, 16):
                        w = (w & ~(1 << (4*i))) | ((0x2ca5 >> (i-2) & 1) << (4*i))
            beats.append(w)
    return beats


def schedule(mode):
    # Source handshakes and expected registered RX handoff two cycles later.
    beats = inputs(mode)
    plan = []
    bounds = []
    for i, w in enumerate(beats):
        if i % 136 == 0:
            if i and mode == "stall2":  # two empty beats between frames
                plan.append(IDLE)
            bounds.append(len(plan))
            if mode == "quiet" and i:
                plan.extend([IDLE]*137)
                continue
            plan.append((1,w,0,0,0))
        if mode == "quiet" and i >= 136:
            continue
        if mode == "abort" and i == 53:
            plan.append((0,0,0,1,0))
            break
        if reserved(w):
            plan.append((1,w,0,0,0))
        flip = int(mode == "silent_flip" and i == 3)
        plan.append((1,w,1,0,flip))
    bounds.append(len(plan))
    return plan+[IDLE]*24, bounds


def exact_scaled(dot, scale):
    # Use Python's binary16 conversion and a dyadic rescale. The product
    # fits exactly in a binary64 significand for every possible dot.
    factor = struct.unpack("<e", scale.to_bytes(2,"little"))[0]
    exp = max(1, scale >> 10)
    exact = dot*factor * 2.0**(25-exp)
    assert exact.is_integer() and -(1<<28) <= exact < (1<<28)
    return int(exact), exp


def replay(mode, pipelined=False):
    plan, bounds = schedule(mode)
    rng = random.Random(888)
    activations = [rng.getrandbits(32) for _ in range(520)]
    if mode == "edge":
        activations = [0x80808080 if (i // 16) % 4 != 2 else 0x7f7f7f7f
                       for i in range(520)]
    idx = nx = pos = done = commits = high = flips = 0
    fault = False
    pending = {}
    queue = deque()
    rows = []
    for t, (iv, data, ready, _, _) in enumerate(plan):
        _, w, rv, err, flip = plan[t-2] if t>=2 else IDLE
        # Testbench XOR acts on the registered wire one cycle before RX.
        inject = plan[t-1][4] if t else 0
        w ^= flip << 1
        start = int(rv and idx % 136 == 0)
        idx += rv
        if rv:
            queue.append(w)
        x = activations[nx]
        xv = not (mode.startswith("stall") and
                  any(a+10 <= t < a+10+int(mode[-1]) for a in bounds[:-1]))
        take = bool(queue and (not pos or xv))
        fault |= bool(err or (len(queue)>2 and not take))
        if take and not pos:
            scales = [(queue[0] >> (16*i)) & 0xffff for i in range(8)]
            fault |= any(s >= 0x7c00 for s in scales)
            dots = [0]*8
        xt = int(take and pos and not fault)
        if take and not fault:
            word = queue.popleft()
            if pos:
                nx += 1
                for row in range(8):
                    dots[row] += sum(signed(word,4,4*row+j)*signed(x,8,j) for j in range(4))
                if pos == 16:
                    for i in range(8):
                        pending[t+(9 if pipelined else 7)+i] = exact_scaled(dots[i], scales[i])
            pos = (pos+1)%17
        if fault:
            queue.clear()
        high = max(high, len(queue))
        ov = int(t in pending and not fault)
        value, exp = pending.get(t,(0,0))
        done += ov
        commit = int(ov and done%64 == 0)
        commits += commit
        flips += flip
        rows.append((iv,data,ready,inject,rv,w,start,err,x,int(xv),xt,int(fault),
                     ov,value & ((1<<29)-1),exp,commit))
    expected_fault = mode in ("stall3","bad_scale","abort")
    assert expected_fault == fault
    if not fault:
        assert commits == (1 if mode == "quiet" else 4) and nx == 128*commits
    if mode == "silent_flip":
        # Same original payload as the quantized run. Bit 1 of weight 0 changed.
        assert flips == 1 and signed(activations[2],8,0) != 0 and commits == 4
    return rows, bounds, dict(mode=mode,cycles=len(rows),weights=nx*32,
                              results=done,commits=commits,peak_skid=high,
                              fault=int(fault),silent_payload_flips=flips)


def save(pipelined=False):
    checks = []
    for mode in CASES:
        rows, bounds, facts = replay(mode, pipelined)
        checks.append(facts)
        with open(mode+".hex","w") as f:
            print(len(rows), bounds[2]+2 if len(bounds)>2 else 0, bounds[-1]+2, file=f)
            for values in rows:
                print(" ".join(format(v,"x") for v in values), file=f)
    with open("verification.csv","w",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=checks[0],lineterminator="\n")
        wr.writeheader()
        wr.writerows(checks)


if __name__ == "__main__":
    save("--pipelined" in sys.argv)
