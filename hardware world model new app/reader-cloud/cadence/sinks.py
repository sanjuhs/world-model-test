"""A bounded terminal queue alternative specifically for 56 aligned groups."""
from collections import deque
from functools import lru_cache
from schedule import PERIODS,shapes,save,ceil,OFFSET

@lru_cache(None)
def dispatch(widths):
    # One FIFO per possible terminal. Up to four independent readers.
    queues=[deque() for _ in widths]
    emitted=[[] for _ in widths]
    n=len(widths)
    first=clock=peak=per_fifo=duplex=0
    while clock<max(widths) or any(queues):
        selected=[]
        for j in range(n):
            k=(first+j)%n
            if not queues[k]:continue
            selected.append(k)
            emitted[k].append(queues[k].popleft())
            duplex+=clock<widths[k]
            if len(selected)==4:break
        if selected:first=(selected[-1]+1)%n
        assert len(set(selected))==len(selected)<=4
        # No combinational bypass. Read old entries before this edge's write.
        for k,w in enumerate(widths):
            if clock<w:queues[k].append((k,clock))
        peak=max(peak,sum(map(len,queues)))
        per_fifo=max(per_fifo,max(map(len,queues)))
        clock+=1
    assert emitted==[[(i,t) for t in range(w)] for i,w in enumerate(widths)]
    return clock-1,peak,per_fifo,duplex

def solve(P):
    tail=budget=fill=words=peak=per_fifo=duplex=0
    for _,count,R,C in shapes(8):
        q=C//512
        assert 56%q==0
        chains=56//q
        n=ceil(R/24)
        trios=ceil(n/chains)
        last=0
        for t in range(trios):
            widths=tuple(max(0,min(72,24*ceil((R-24*(t*chains+j))/8))) for j in range(chains))
            done,queue,depth,rw=dispatch(widths)
            assert done<P
            peak=max(peak,queue)
            per_fifo=max(per_fifo,depth)
            duplex+=count*rw
            words+=count*sum(widths)
            # Final hop result on release + Q. Count the full physical drain too.
            last=max(last,t*P+OFFSET+q+done,t*P+OFFSET+(q-1)+72)
        fill+=count*96*q
        budget+=count*trios*P
        tail+=count*max(0,last-trios*P)
    total=fill+budget+tail
    return dict(model_B=8,groups=56,layout='ordered',guard=32,period=P,consumers=4,
                terminal_fifos=7,max_depth=per_fifo,peak_words=peak,
                fifo_reads=words,fifo_writes=words,simultaneous_read_write=duplex,
                tail_cycles=tail,total_cycles=total,dense_ms=round(total*6e-6,6))

if __name__=='__main__':
    save('sinks',[solve(p) for p in PERIODS])
