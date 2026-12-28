"""Independent interval checks over all physical chunks plus timed packet replays."""
from collections import defaultdict
from pathlib import Path
import csv
import io
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open() as f:
        for r in csv.DictReader(f):
            yield {k:(v if k=='projection' else int(v)) for k,v in r.items()}


def conflict(start,end,bank):
    order=np.lexsort((start,bank))
    i,j=order[:-1],order[1:]
    return bool(np.any((bank[i]==bank[j]) & (end[i]>start[j])))


def verify(r):
    rows,q,g = r['rows'],r['cols']//512,r['groups']
    P,p = r['period'],r['positions']
    # Construct each stripe's path in column order, then replay node order.
    stripe,chunk=np.indices(((rows+23)//24,q),dtype=np.int64)
    ident=(stripe*q+chunk).ravel()
    t,k=np.divmod(ident,g)
    T=int(t[-1])+1
    assert T==r['trios'] and len(ident)==r['live_chunks']
    width=np.minimum(((rows-24*stripe.ravel()+7)//8)*8,24)*p
    c=chunk.ravel()
    first=c==0
    carry=(~first)&(k==0)
    bypass=(~first)&(~carry)
    begin=196+t*P+k
    # Last register presents its first scalar one cycle after begin.
    arrival=np.roll(begin,1)+1
    assert np.all(arrival[bypass]==begin[bypass])
    assert np.all(arrival[carry]+width[carry]<=begin[carry]-2)
    assert np.all(width[~first]==np.roll(width,1)[~first])
    assert width[first].sum()==r['source_scalars']
    assert width[~first].sum()==r['merged_scalars']
    assert width[carry].sum()==r['buffered_scalars']==r['buffer_reads']==r['buffer_writes']
    assert int(carry.sum())==r['wrap_packets']
    writes,reads=arrival[carry],begin[carry]-2
    starts=np.r_[writes,reads]
    ends=starts+np.tile(width[carry],2)
    single=conflict(starts,ends,np.zeros(len(starts),int))
    banks=2 if single else int(bool(len(starts)))
    assert banks==r['buffer_macros']
    parity=np.tile(t[carry]%2,2) if single else np.zeros(len(starts),int)
    assert not conflict(starts,ends,parity)
    # One node may see the same row multiple times. Each arrival must
    # correspond to the next column in that exact row.
    assert np.all(c[~first]==np.roll(c,1)[~first]+1)
    assert np.all(stripe.ravel()[~first]==np.roll(stripe.ravel(),1)[~first])
    # Independent 128-bit activation allocation including dummy slots.
    columns=(np.arange(T*g).reshape(T,g)%q)
    destinations=np.zeros((g,q),bool)
    destinations[np.arange(g)[None,:],columns]=True
    used=destinations.sum(axis=1)*p*32
    assert np.all(destinations.any(axis=0))
    assert int(used.sum())==r['fill_writes']
    assert int(((used+255)//256).sum())==r['activation_macros']
    assert int((columns[:-1]!=columns[1:]).sum())==r['slot_changes']
    assert p*32*columns.size==r['reads']
    assert p*32*len(ident)==r['active_reads']
    assert int(columns.size-len(ident))==r['dummy_chunks']
    assert p*32*q==r['fill_cycles']
    assert r['padded_weights']==columns.size*24*512
    # Independent per-node output service and optional serialized gather.
    terminal=c==q-1
    deliver=begin[terminal]+1
    sizes=width[terminal]
    stop=deliver+sizes
    peaks=np.arange(1,len(stop)+1)-np.searchsorted(np.sort(stop),deliver,side='right')
    assert peaks.max()==r['sink_ports']
    issued=sizes.cumsum()-sizes
    fifo=np.maximum.accumulate(deliver-issued)+issued
    assert (fifo-deliver).max()==r['single_sink_wait']
    total=T*P
    assert int(stop.max())-1-total==r['useful_tail_cycles']
    drain=(T-1)*P+196+g-1+72
    assert drain-total==r['tail_cycles']
    assert max(fifo[-1]+sizes[-1]-1,drain)-total==r['single_sink_tail_cycles']
    assert r['guard_ok']==int(196+g-1+72<=196+P-40)
    assert r['dwell_ok']==int(22+g-1<=min(114,P-82))
    return len(ident)


def packet(rows,q,g,P,p,banks):
    """Replay each scalar at its exact cycle through a register or one SRAM."""
    tasks=[]
    width={}
    def value(row,col,index):
        # Mixed signs and high magnitudes exercise >60-bit totals.
        return ((1<<56)+7919*row+37*col+11*index)*(-1 if (index%3==0 or col%9==0) else 1)
    for row in range((rows+23)//24):
        w=p*min(24,((rows-24*row+7)//8)*8)
        width[row]=w
        for col in range(q):
            t,k=divmod(row*q+col,g)
            for j in range(w):
                ts=196+P*t+k+j
                tasks.append((ts,'hop',row,col,k,j,0))
                if k==0 and col:
                    assert banks
                    bank=t%banks
                    tasks.append((ts-2,'read',row,col,0,j,bank))
                    tasks.append((196+P*(t-1)+g+j,'write',row,col,0,j,bank))
    # The physical carry enters the SRAM write port while an older
    # read response can enter node zero's hop. These are separate buses.
    wire,ram,out,prefetch={},{},{},{}
    ports=set()
    sources=merges=buffered=0
    hi=0
    for ts,kind,row,col,k,j,b in sorted(tasks):
        if kind!='hop':
            if (ts,b) in ports:
                raise ValueError('two commands on one port')
            ports.add((ts,b))
            if kind=='write':
                assert (b,j) not in ram
                ram[b,j]=wire.pop((ts,0))
                buffered+=1
            else:
                assert (ts+2,0) not in prefetch
                prefetch[ts+2,0]=ram.pop((b,j))
            continue
        inlet=prefetch if k==0 else wire
        if col:
            r,c,lane,x=inlet.pop((ts,k))
            assert (r,c,lane)==(row,col-1,j)
            merges+=1
        else:
            assert (ts,k) not in inlet
            x=0
            sources+=1
        y=(x+value(row,col,j)+(1<<64))%(1<<65)-(1<<64)
        hi=max(hi,abs(y))
        if col==q-1:
            assert (row,j) not in out
            out[row,j]=y
        else:
            addr=(ts+1,(k+1)%g)
            assert addr not in wire
            wire[addr]=(row,col,j,y)
    assert not wire and not ram and not prefetch
    for row,w in width.items():
        for j in range(w):
            assert out[row,j]==sum(value(row,c,j) for c in range(q))
    assert len(out)==sources and merges==sources*(q-1)
    return dict(rows=rows,chunks=q,groups=g,period=P,positions=p,buffer_macros=banks,
                source_scalars=sources,merged_scalars=merges,buffered_scalars=buffered,
                commands=len(ports),peak_magnitude=hi)


def run():
    summary=defaultdict(lambda:[0,0,0])
    for r in read('projections.csv'):
        n=verify(r)
        record=summary[r['model_B'],r['positions']]
        record[0]+=1
        record[1]+=n
        record[2]+=r['wrap_packets']
    print('model/positions: schedules, live chunks checked, carry bursts checked')
    for key,counts in summary.items():
        print(key,counts)
    # Partial stripes of 8, 16 and 24 slots. Include Q>G and Q<G.
    cases=[(101,28,8,138,1,2),(111,27,9,150,1,2),(117,8,9,196,1,2),
           (101,28,16,138,3,2),(111,8,12,160,3,1),(117,8,32,196,1,0),
           (101,27,24,150,1,1),(117,10,20,150,3,0)]
    records=[packet(*a) for a in cases]
    s=io.StringIO(newline='')
    wr=csv.DictWriter(s,fieldnames=list(records[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(records)
    if '--save' in sys.argv:
        (HERE/'packets.csv').write_text(s.getvalue())
    else:
        assert (HERE/'packets.csv').read_text()==s.getvalue()
    print('8 signed packet simulations passed')


if __name__=='__main__':
    run()
