"""Start lanes in pairs ahead of common output to remove a staging bank."""
from collections import Counter
from math import ceil
import hashlib,numpy as np
from stripe_order import streams,N,STEP,DEPTH,pick,save,HERE,plans,tick

def preload(words):
    # Physical port i begins i//2 active edges before beat zero. No wire
    # permutation. Prefix consists entirely of ignored, unframed zeros.
    nibbles=np.array([[(w>>(4*j))&15 for j in range(N)] for w in words],np.uint64)
    ports=[]
    for i,x in enumerate(nibbles.T):
        n=(len(x)+i//2)
        a=np.pad(x,(i//2,(-n)%STEP)).reshape(-1,STEP)
        ports.append(np.bitwise_or.reduce(a<<(4*np.arange(STEP,dtype=np.uint64)),axis=1))
    return ports

def execute(pattern,words,P):
    memory=preload(words)
    active=[tick(k//138,k%138,P) for k in range(len(words))]
    # Intentional 19-tick pause inside a word in addition to natural gaps.
    active=[t+19*(i>=333) for i,t in enumerate(active)]
    run=list(range(-15,0))+active
    base={slot:k-15 for k,slot in enumerate(run)}
    requests=Counter()
    observed=[0]*len(words)
    guard=10000
    for i,line in enumerate(memory):
        start=-(i//2)
        contents={divmod(j,DEPTH):int(v) for j,v in enumerate(line)}
        phase=0
        word=0
        index=0
        previous=None
        for launch in run:
            t=base[launch]
            if t<start:continue
            if phase==0:
                issue=launch-15
                requests[issue]+=1
                if previous is not None:guard=min(guard,issue-previous)
                previous=launch
                word=contents[divmod(index,DEPTH)]
                index+=1
            phase=(phase+1)%16
            if t<0:assert word&15==0
            else:observed[t]|=(word&15)<<(i*4)
            word>>=4
        assert index==len(line) and word==0
    assert observed==words and guard>=1 and max(requests.values())==2
    reads=sum(requests.values())
    assert reads==2*(len(words)+15)
    return dict(mode=pattern,period=P,beats=len(words),launch_length=active[-1]+16,reads=reads,
                checked_bits=len(words)*128,overread_bits=reads*64-len(words)*128,
                first_read_ns=2*min(requests),peak_issued=max(requests.values()),
                min_post_take_ns=guard*2,lead_ns=30,
                trace_sha256=hashlib.sha256(b''.join(x.to_bytes(16,'little') for x in observed)).hexdigest())

def results():
    for pattern,words in streams():
        for p in (138,163,196):
            for count in (1,20):
                yield execute(pattern,words*count,p)

def activity():
    for pattern,words in streams():
        # Eight repeats, partial startup and tail. Each stripe starts and
        # finishes at zero. Monitor transitions across successive 64b reads.
        for j,line in enumerate(preload(words*8)):
            seq=np.r_[np.uint64(0),line,np.uint64(0)]
            rises=sum(int(x).bit_count() for x in seq[1:]&~seq[:-1])
            yield dict(mode=pattern,port=j,reads=len(line),rises=rises,fraction=rises/(64*len(line)))

def geometry():
    for r in plans():
        b=r['trios']*414
        g=r['groups']
        amount=[ceil((b+i//2)/16) for i in range(N)]
        per=[ceil(x/DEPTH) for x in amount]
        count=g*sum(per)
        assert sum(amount)==2*(b+15)
        reserve=32*g+8+60
        bits=64*g*sum(amount)
        yield dict(model_B=r['model_B'],groups=g,period=r['period'],trios=r['trios'],
            sites_per_stripe=max(per),macros=count,active=N*g,read_B=bits//8,wire_B=b*g*16,
            excess_B=g*240,first_wake_ns=-reserve,initial_ticks=15,
            min_first_service_ns=30,min_reuse_ns=32,min_set_span_ns=32*DEPTH,
            spare_between_wakes_ns=32*DEPTH-reserve)

if __name__=='__main__':
    save(HERE/'offset.csv',list(results()))
    save(HERE/'offset_activity.csv',list(activity()))
    save(HERE/'offset_plans.csv',list(geometry()))
