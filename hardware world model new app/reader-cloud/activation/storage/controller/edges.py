"""Count independent gated rising edges, sink activity and SRAM-Q toggles from Icarus."""
import collections
from pathlib import Path
import sys
from extract import HERE, JOINED, save


def count(d, name, mode):
    text=(d/(mode+'.vcd')).read_text()
    header,body=text.split('$enddefinitions $end')
    sinks=collections.Counter()
    gates=set()
    clk=None
    for line in header.splitlines():
        if not line.startswith('$var wire '):
            continue
        _,_,width,index,signal,*_=line.split()
        if signal=='clk' and clk is None:
            clk=index
        if signal=='ECK':
            gates.add(index)
        if signal=='CK':
            sinks[index]+=1
        if signal=='q' and int(width)>1000:
            q=index
    ids=gates|{clk}|set(sinks)
    edges=collections.Counter()
    state={}
    old=None
    q_up=q_down=0
    for line in body.splitlines():
        if not line:
            continue
        if line[0]=='b' and line.endswith(' '+q):
            x=int(line.split()[0][1:],2)
            if old is not None:
                q_up+=(x & ~old).bit_count()
                q_down+=(old & ~x).bit_count()
            old=x
        elif line[0] in '01xz' and line[1:] in ids:
            signal=line[1:]
            assert line[0] in '01'
            if state.get(signal)=='0' and line[0]=='1':
                edges[signal]+=1
            state[signal]=line[0]
    assert edges[clk]==548 and old is not None,(name,mode,clk,edges[clk],old is not None)
    assert all(edges[x]==548 for x in set(sinks)-gates)
    n=sum(sinks[x] for x in gates)
    e=sum(edges[x]*sinks[x] for x in gates)
    quiet=mode=='quiet'
    if name=="flat":
        assert not gates
    else:
        assert n==(384 if name.startswith('raw') else 480)
        # One 96-bit history write per consumption plus 49,152 storage-bit writes.
        assert e==(0 if quiet else 2*49152),(name,mode,n,e)
    assert (q_up==q_down==0) == quiet
    return dict(layout=name,pattern=mode,clock_cycles=edges[clk],gates=len(gates),
                gated_sinks=n,max_fanout=max((sinks[x] for x in gates),default=0),
                gated_sink_rises=e,possible_rises=n*548,q_rises=q_up,q_falls=q_down)


def run(tmp):
    for name in JOINED:
        d=tmp/name/'repaired'
        a,b,c=[count(d,name,m) for m in ('random','quantized','quiet')]
        assert dict(a,pattern='quantized')==b
        yield from [a,b,c]


if __name__=='__main__':
    save(HERE/'edges.csv',list(run(Path(sys.argv[1]))))
