"""Sequentially serve the exact TX handshakes from interleaved 64-bit ROM pairs."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import csv
import random
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'reduction/fixed'))
from prepare import encode,spread,RESERVED

WIDTH=16                 # bytes in a pair of reads
DEPTH=2048
PERIODS=(138,163,196)
FRAME={'dense':2193,'aligned':2208}
READ_AHEAD=5             # Stage at t+3. First payload must be ready before the marker edge.


def read(file):
    with (D/file).open() as f:
        return list(csv.DictReader(f))


def save(file,rows):
    rows=list(rows)
    with (D/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:f'{v:.12g}' if isinstance(v,float) else v for k,v in row.items()})
    print(file,len(rows))


def tick(frame,beat,period):
    """Fast slot inside a train of trios. Add nonnegative gaps at projection boundaries."""
    return frame//3*period*3+frame%3*138+beat


def request(line,period,fmt,pairs):
    """Location and issue tick for the line containing a mask and/or a body suffix."""
    frame,index=divmod(line*WIDTH,FRAME[fmt])
    beat=(index+15)//16
    block,pair=divmod(line,pairs)
    stripe,row=divmod(block,DEPTH)
    return tick(frame,beat,period)-READ_AHEAD,stripe,pair,row


@lru_cache(None)
def fixtures(n):
    rng=random.Random(19403)
    out=[]
    for f in range(n):
        # Force a varying mask by making candidate values collide with the comma.
        words=[rng.getrandbits(128) for _ in range(136)]
        for i in range(f%121):
            words[i]=spread(RESERVED^i)
        m,data=encode(words)
        out.append((m,[w.to_bytes(16,'little') for w in data]))
    return out


def replay(period,fmt,pairs,n=153,trace=None):
    frames=fixtures(n)
    header=FRAME[fmt]-137*16
    raw=b''.join(bytes([m])+bytes(header-1)+b''.join(words) for m,words in frames)
    raw+=bytes((-len(raw))%16)
    returns={}
    prev={}
    spacing=[]
    for line in range(len(raw)//16):
        issue,stripe,pair,row=request(line,period,fmt,pairs)
        first=2*(stripe*pairs+pair)
        if first in prev:
            when,addr=prev[first]
            assert row==addr+1
            spacing.append(2*(issue-when))
        else:
            assert row==0
        prev[first]=(issue,row)
        assert issue+3 not in returns
        # The two 64-bit halves are read from the same local row in adjacent banks.
        absolute=((first//2)//pairs*DEPTH+row)*pairs+first//2%pairs
        lo=raw[absolute*16:absolute*16+8]
        hi=raw[absolute*16+8:absolute*16+16]
        returns[issue+3]=lo+hi
        if trace is not None and (line<=3 or 134<=line<=141 or 409<=line<=417 or
            2048*pairs-4<=line<=2048*pairs+3 or 2190<=line<=2197):
            trace.append(dict(period=period,packing=fmt,pairs=pairs,line=line,
                issue_tick=issue,stage_tick=issue+3,need_tick=issue+READ_AHEAD,
                bank0=first,bank1=first+1,address=row))
    # Compare every consumed byte to independently framed test vectors, including
    # data pre-driven during a marker. Contents are available one tick after capture.
    queue=bytearray()
    peak=0
    for t in range(-1,tick(n-1,137,period)+1):
        queue+=returns.pop(t-1,b'')
        peak=max(peak,len(queue))
        if t<0:
            continue
        trio,phase=divmod(t,3*period)
        if phase>=414:
            continue
        k,beat=divmod(phase,138)
        mask,body=frames[3*trio+k]
        if beat==0:
            assert queue[0]==mask and queue[header:header+16]==body[0]
            del queue[:header]
        else:
            assert queue[:16]==body[beat-1]
            del queue[:16]
    assert not returns and len(queue)<16 and peak<=48
    return dict(period=period,packing=fmt,pairs=pairs,frames=n,markers=n,body_words=n*137,
                reads=len(raw)//8,sets=(len(prev)+pairs-1)//pairs,min_same_bank_ns=min(spacing),
                peak_queue_bytes=peak,tail_pad_bytes=len(queue))


def screens(rows):
    for r in rows:
        for corner in read('limits.csv'):
            span=r['min_same_bank_ns']
            q=float(corner['max_Q_ns'])
            margin=span-float(corner['min_cycle_ns'])
            half=span/2
            a=half-max(float(corner[key]) for key in ('A_setup_ns','A_hold_ns','CEB_setup_ns','CEB_hold_ns'))
            pulse=half-float(corner['pulse_ns'])
            yield dict(period=r['period'],packing=r['packing'],pairs=r['pairs'],corner=corner['corner'],
                cycle_margin_ns=margin,pulse_margin_ns=pulse,address_margin_ns=a,
                two_tick_Q_margin_ns=4-q,three_tick_Q_margin_ns=6-q,
                isolated_timing=int(min(margin,pulse,a,6-q)>0))


if __name__=='__main__':
    trace=[]
    samples=[replay(p,m,k,trace=trace if k==3 else None) for p in PERIODS for m in FRAME for k in (1,2,3)]
    save('replay.csv',samples)
    save('trace.csv',trace)
    save('timing.csv',screens(samples))
