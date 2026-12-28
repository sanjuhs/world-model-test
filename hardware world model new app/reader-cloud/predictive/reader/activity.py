"""Count actual clock events through named gate sinks and output toggles in the steady VCD."""
from pathlib import Path
import re,sys,csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'replay'))
from count import sources,saved


def analyze(task):
    root,name,tag=task
    tx=name.startswith('tx')
    pair='base' if name=='tx' else name
    folder=root/('check_'+pair)
    path=(folder/(tag+'.vcd'))
    graph=sources((root/name/'gates.v').read_text())
    scope='sender' if tx else 'receiver'
    outputs={'tx_data'} if tx else {'rx_data','rx_valid','rx_start','rx_error'}
    pins={}
    clock={}
    gated={}
    levels=[]
    with path.open('rb') as f:
        for line in f:
            if line.startswith(b'$enddefinitions'):
                break
            if line.startswith(b'$scope'):
                levels.append(line.split()[2].decode())
            elif line.startswith(b'$upscope'):
                levels.pop()
            elif line.startswith(b'$var wire') and levels[1]==scope:
                key,signal=line.split()[3:5]
                signal=signal.decode()
                if len(levels)==2 and signal in outputs:
                    pins[key]=signal
                if len(levels)==2 and signal=='clk':
                    clk=key
                if signal=='CLK' and levels[-1] in graph:
                    clock[levels[-1]]=key
                if signal=='GCLK':
                    gated[levels[-1]]=key
        assert len(pins)==len(outputs) and len(clock)==len(graph)
        assert set(graph.values())==set(gated)|{'clk'}
        clocks=set(clock.values())|set(gated.values())|{clk}
        values={}
        rises=Counter()
        flips=Counter()
        for line in f:
            if line.startswith(b'b'):
                value,key=line[1:].split()
                if key in pins:
                    x=int(value,2)
                    if key in values:
                        flips[key]+=(x^values[key]).bit_count()
                    values[key]=x
            elif line[0] in b'01xz':
                key=line[1:-1]
                if key in clocks or key in pins:
                    assert line[0] in b'01'
                    v=line[0]
                    if key in values and values[key]!=v:
                        flips[key]+=1
                        if v==49:
                            rises[key]+=1
                    values[key]=v
    mode,period=tag.split('_')
    assert rises[clk]==12*int(period)
    source={**gated,'clk':clk}
    for ff,driver in graph.items():
        assert rises[clock[ff]]==rises[source[driver]]
    gated_edges=sum(rises[clock[ff]] for ff,driver in graph.items() if driver!='clk')
    all_edges=sum(rises[key] for key in clock.values())
    assert gated_edges==(0 if mode=='quiet' else 1644*len(gated)*16)
    return dict(build=name,mode=mode,period=int(period),cycles=rises[clk],gates=len(gated),
                dffs=len(clock),gated_ff_rises=gated_edges,all_ff_rises=all_edges,
                output_flips=sum(flips[key] for key in pins))


if __name__=='__main__':
    root=Path(sys.argv[1])
    tasks=[(root,name,f'{mode}_{period}') for name in ('tx','txbuf','base','parity','both')
           for period in (138,196) for mode in ('quiet','random','quantized')]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(analyze,tasks))
    saved(HERE/'activity.csv',rows)
    print('activity',len(rows))
