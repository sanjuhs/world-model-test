"""Count one- and three-position scheduling events. No energy prices."""
import csv
from collections import defaultdict, deque
from math import gcd
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'reduction'))
from network import shapes

GROUPS = (8,9,10,12,14,16,20,24,28,32)
PERIODS = (138,150,160,196)
OFFSET = 196
PACK = 72
GUARD = 40


def ceil_div(a,b):
    return (a+b-1)//b


def projection(m,g,period,positions,name,count,rows,cols):
    q = cols//512
    assert q*512==cols and positions in (1,3)
    stripes = ceil_div(rows,24)
    total = stripes*q
    T = ceil_div(total,g)
    sent = ceil_div(rows,8)*8
    W = 24*positions
    final = (sent-24*(stripes-1))*positions
    # Node k sees columns (k+t*g) mod q, including the dummy final cells.
    slots = q//gcd(g,q)
    assert T >= slots+2
    words = 32*positions
    banks = ceil_div(slots*words,256)
    # A carry at the start of t is needed unless t*g is a row boundary.
    wraps = T-1-(T-1)//slots
    wraps_final = T-1-((stripes-1)*q)//g
    buffered = W*wraps - (W-final)*wraps_final
    # W writes in the previous interval must finish before two-cycle prefetch.
    assert period-g-W-2>=0
    # The read of t conflicts with the write for t+1 iff both wraps
    # exist and W>g+2. Use alternating banks in that case.
    overlap = slots>=3 and W>g+2
    buffers = 2 if overlap else int(wraps>0)
    assert not overlap or stripes*q>2*g
    # Independent terminal outputs, plus an optional single FIFO consumer.
    finish=free=wait=ports=0
    open_until=deque()
    for stripe in range(stripes):
        t,k = divmod((stripe+1)*q-1,g)
        width = final if stripe==stripes-1 else W
        arrival = t*period+OFFSET+k+1
        while open_until and open_until[0]<=arrival:
            open_until.popleft()
        open_until.append(arrival+width)
        ports=max(ports,len(open_until))
        finish=max(finish,arrival+width-1)
        wait=max(wait,free-arrival)
        free=max(free,arrival)+width
    # Last permitted scalar is sampled one cycle after the final hop input.
    budget = T*period
    drain = (T-1)*period+OFFSET+g-1+PACK
    assert drain>=finish
    margin = period-PACK-GUARD-(g-1)
    # Existing 72-slot packer accepts the next capture after dwell + 82.
    dwell = 22+g-1
    active_margin = min(114,period-82)-dwell
    return dict(model_B=m,groups=g,period=period,positions=positions,projection=name,
                repeats=count,rows=rows,cols=cols,chunks=q,stripes=stripes,
                trios=T,live_chunks=total,dummy_chunks=g*T-total,
                logical_weights=rows*cols,padded_weights=g*T*24*512,
                padding_weights=g*T*24*512-rows*cols,
                fill_cycles=q*words,fill_writes=g*slots*words,reads=g*T*words,
                active_reads=total*words,activation_slots=slots,
                activation_banks_per_group=banks,activation_macros=banks*g,
                slot_changes=g*(T-1)*int(slots>1),
                source_scalars=sent*positions,merged_scalars=sent*positions*(q-1),
                buffered_scalars=buffered,wrap_packets=wraps,
                buffer_reads=buffered,buffer_writes=buffered,buffer_macros=buffers,
                max_wrap_occupancy=W*int(wraps>0),
                read_write_overlap=max(0,W-g-2)*int(overlap),
                cycles_budget=budget,tail_cycles=drain-budget,
                useful_tail_cycles=finish-budget,
                single_sink_tail_cycles=max(drain,free-1)-budget,
                sink_ports=ports,single_sink_wait=wait,
                guard_margin=margin,guard_ok=int(margin>=0),
                max_dwell=dwell,dwell_margin=active_margin,dwell_ok=int(active_margin>=0))


TOTAL = ('trios','live_chunks','dummy_chunks','logical_weights','padded_weights',
         'padding_weights','fill_cycles','fill_writes','reads','active_reads',
         'slot_changes','source_scalars','merged_scalars','buffered_scalars',
         'wrap_packets','buffer_reads','buffer_writes','cycles_budget','tail_cycles',
         'useful_tail_cycles','single_sink_tail_cycles')
PEAK = ('activation_slots','activation_banks_per_group','activation_macros',
        'buffer_macros','max_wrap_occupancy','read_write_overlap','sink_ports',
        'single_sink_wait','max_dwell')
LOW = ('guard_margin','guard_ok','dwell_margin','dwell_ok')


def project():
    for m in (8,14):
        for g in GROUPS:
            for period in PERIODS:
                for positions in (1,3):
                    for shape in shapes(m):
                        yield projection(m,g,period,positions,*shape)


def summarize(projections):
    work=defaultdict(list)
    for r in projections:
        key = tuple(r[k] for k in ('model_B','groups','period','positions'))
        work[key].append(r)
    for (m,g,period,positions),batch in work.items():
        assert len(batch)==5
        data={key:sum(r[key]*r['repeats'] for r in batch) for key in TOTAL}
        data.update({key:max(r[key] for r in batch) for key in PEAK})
        data.update({key:min(r[key] for r in batch) for key in LOW})
        assert data['logical_weights']==m*10**9
        assert data['cycles_budget']==period*data['trios']
        cycles=data['fill_cycles']+data['cycles_budget']+data['tail_cycles']
        yield dict(model_B=m,groups=g,period=period,positions=positions,**data,
                   total_cycles=cycles,pass_ms=round(cycles*6e-6,6),
                   passes_per_second=round(1e9/(6*cycles),6))


def save(name,rows):
    with (HERE/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


if __name__=='__main__':
    records=list(project())
    save('projections.csv',records)
    save('passes.csv',list(summarize(records)))
