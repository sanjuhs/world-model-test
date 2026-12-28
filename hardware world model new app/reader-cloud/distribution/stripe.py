"""Byte-level feasibility of concurrent fixed-width stripes with pre-expanded markers."""
from collections import Counter, defaultdict, deque
import math
import sys
from model import HERE, read, save

sys.path.insert(0, str(HERE.parent/'storage-service'))
from schedule import DEPTH, fixtures, tick, RESERVED

NFRAMES = 153
# A gap skips the R/W schedule and holds the current read bytes on each stripe.


def records():
    for mask, body in fixtures(NFRAMES):
        # TX marker contains comma, 8-bit mask and complemented copy at 4-bit pitch.
        value = (RESERVED << 2) | (mask << 16) | ((mask ^ 255) << 24)
        head = sum(((value >> i) & 1) << (4*i) for i in range(32))
        yield head.to_bytes(16,'little')
        yield from body


def experiment(s, period):
    width = 16//s
    # Integer count of 2 ns beats served from each 64-bit read.
    run = 8//width
    banks = math.ceil(max(float(a['min_cycle_ns']) for a in read('../storage-service/limits.csv'))/(run*2))
    ref = list(records())
    assert len(ref)==138*NFRAMES
    need = [tick(i//138,i%138,period) for i in range(len(ref))]
    busy, prev, outputs, memory = Counter(), {}, defaultdict(list), {}
    spacing = []
    queue = [deque() for _ in range(s)]
    for port in range(s):
        raw = b''.join(word[width*port:width*(port+1)] for word in ref)
        raw += bytes((-len(raw))%8)
        for word in range(len(raw)//8):
            group, lane = divmod(word, banks)
            page, row = divmod(group, DEPTH)
            address = port, page, lane, row
            assert address not in memory
            memory[address] = raw[word*8:word*8+8]
    for j in range(0,len(ref),run):
        for port in range(s):
            issue = need[j]-4-port%run
            busy[issue] += 1
            linear = j//run
            bank = (port, linear//(banks*DEPTH), linear%banks)
            row = linear//banks%DEPTH
            if bank in prev:
                spacing.append(2*(issue-prev[bank]))
            prev[bank] = issue
            # Ideal ROM return after 6 ns and one tick before consumption.
            outputs[issue+4].append((port, memory[(*bank,row)]))
    consume = dict(zip(need,ref))
    peak = 0
    for t in range(min(outputs),need[-1]+1):
        for port, row in outputs.pop(t, ()):
            queue[port].extend(row)
        peak = max(peak,max(map(len,queue)))
        if t in consume:
            word = bytes(q.popleft() for q in queue for _ in range(width))
            assert word==consume[t]
    assert not outputs and peak<=16 and max(busy.values())==2
    assert min(spacing) > max(float(a['min_cycle_ns']) for a in read('../storage-service/limits.csv'))
    assert all(not any(q) and len(q)<8 for q in queue)
    target, = [a for a in read('../storage-service/capacity.csv') if a['packing']=='aligned'
               and a['model_B']=='8' and a['groups']=='56' and int(a['period'])==period]
    words = math.ceil(int(target['frames'])//56*138/run)
    depth = math.ceil(words/(DEPTH*banks))
    return dict(stripes=s, period=period, bits_per_beat=width*8, contacts_per_stripe=width*2,
                banks_per_stripe=banks, active_banks=s*banks, reads_per_tick=max(busy.values()),
                min_same_bank_ns=min(spacing), first_issue_lead_ns=-min(busy)*2,
                peak_bytes_stripe=peak, verified_beats=len(need), checked_banks=len(prev),
                banks_8B_56=56*s*banks*depth, read_B_8B_56=56*s*words*8)


if __name__=='__main__':
    save('stripe.csv', (experiment(s,p) for s in (4,16) for p in (138,163,196)))
