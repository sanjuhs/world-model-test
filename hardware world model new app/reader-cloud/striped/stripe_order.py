"""Distribute pre-expanded 128-bit beats over 32 ROM stripes. One clear 64-bit word per 16 beats."""
from pathlib import Path
import csv,hashlib,math,sys,subprocess,tempfile
from collections import Counter,defaultdict
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'storage-service'))
from schedule import tick,DEPTH,RESERVED
from system import rows,pick,save
N=32
STEP=16

def streams():
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run([sys.executable,'-B',ROOT/'reduction/fixed/prepare.py'],cwd=temp,
                        stdout=subprocess.DEVNULL,check=True)
        for pattern in ('random','quantized'):
            def read(name):return [int(w,16) for w in Path(temp,pattern+'.'+name).read_text().split()]
            mask=read('mask')
            body=read('wire')
            active=[]
            for i,m in enumerate(mask):
                mark=(RESERVED<<2)|(m<<16)|((m^255)<<24)
                marker=sum(((mark>>j)&1)<<(4*j) for j in range(32))
                active.extend([marker,*body[i*137:i*137+137]])
            assert len(active)==12*138
            digest=hashlib.sha256(b''.join(k.to_bytes(16,'little') for k in active)).hexdigest()
            assert digest==pick(ROOT/'translation/windows.csv',pattern=pattern)['trace_sha256']
            yield pattern,active

def pack(words):
    # The first 4-bit nibble leaves on the first four phases, low bit first.
    a=np.array([[(x>>(4*i))&15 for i in range(N)] for x in words],dtype=np.uint64)
    pad=(-len(words))%STEP
    a=np.pad(a,((0,pad),(0,0))).reshape(-1,STEP,N)
    return np.bitwise_or.reduce(a<<(4*np.arange(STEP,dtype=np.uint64))[None,:,None],axis=1)

def replay(pattern,words,P,phase):
    # Vary the start of the first bank boundary. This trace reaches two pages
    # in each lane even without a group-wide artificial memory reset.
    ram=pack(words)
    due=[tick(k//138,k%138,P) for k in range(len(words))]
    # One isolated extra pause during a partial word.
    due=[t+19*(j>=333) for j,t in enumerate(due)]
    need=due[::STEP]
    assert min(np.diff(need))>=16
    count=Counter()
    capture=defaultdict(list)
    previous={}
    hot=0
    for k,t in enumerate(need):
        page,row=divmod(phase+k,DEPTH)
        for port in range(N):
            # One pair per fast slot. Reserve 32 ns for memory + tree and
            # at least one more edge for the transfer to the local serializer.
            read=t-17-port//2
            count[read]+=1
            if port in previous:assert read-previous[port]>=16
            previous[port]=read
            capture[read+16].append((port,k,page,row))
            hot=max(hot,page)
    assert max(count.values())==2
    check=dict(zip(due,words))
    ready=[None]*N
    register=[0]*N
    emitted=0
    for t in range(min(capture),due[-1]+1):
        if t in check:
            word=0
            for i in range(N):
                if emitted%STEP==0:
                    assert ready[i] is not None and ready[i][0]==emitted//STEP
                    register[i]=ready[i][1]
                    ready[i]=None
                word|=(register[i]&15)<<(i*4)
                register[i]>>=4
            assert word==check[t]
            emitted+=1
        # Nonblocking update. A just-consumed slot may be replaced at this edge.
        for port,k,page,row in capture.pop(t,()):
            assert ready[port] is None
            ready[port]=k,int(ram[page*DEPTH+row-phase,port])
    assert emitted==len(words) and not capture and not any(ready) and not any(register)
    return dict(mode=pattern,period=P,beats=emitted,edges=due[-1]+1,
                read64=int(ram.size),used_pages=hot+1,peak_reads=2,lead_ns=2*(due[0]-min(count)),
                terminal_padding_bits=int(ram.size)*64-emitted*128,checked_bits=128*emitted)

def traces():
    activity=[]
    events=[]
    for pattern,words in streams():
        # Two successive traces exactly fill each 64-bit channel.
        ram=pack(words*2)
        assert ram.size*64==len(words)*256
        for i,channel in enumerate(ram.T):
            rises=sum(int(x & ~channel[k-1]).bit_count() for k,x in enumerate(channel))
            activity.append(dict(mode=pattern,port=i,words=len(channel),rises=rises,
                                 fraction=rises/(64*len(channel))))
        for p in (138,163,196):
            # 20 traces cross a natural 2048-row boundary. Also test a partial
            # final word and an early boundary half way through a trio.
            events.append(replay(pattern,words*20,p,0))
            events.append(replay(pattern,words,p,DEPTH-5))
    return activity,events

def geometry(m,g,p,trios):
    beats=trios*414
    read=math.ceil(beats/16)
    blocks=math.ceil(read/DEPTH)
    capacity=g*N*blocks
    area=float(rows(ROOT/'storage-service/limits.csv')[0]['area_mm2'])
    return dict(model_B=m,groups=g,period=p,trios=trios,sites_per_stripe=blocks,macros=capacity,
        raw_mm2=capacity*area,active=g*N,awake_during_wake=g*N*2,wire_B=beats*16*g,
        read_B=read*g*N*8,unread_B=capacity*16384-read*g*N*8,min_reuse_ns=32,
        min_set_span_ns=32*DEPTH,lead_ns=64+8+g*N)

def plans():
    for r in rows(ROOT/'storage-service/startup.csv'):
        k={j:int(r[j]) for j in ('model_B','groups','period')}
        row=pick(ROOT/'cadence/passes.csv',**k,guard=32,layout='ordered')
        yield geometry(*k.values(),int(row['trios']))
    sys.path.insert(0,str(ROOT/'direct'))
    from estimate import route_plan
    for m,g,p in ((8,9,163),(8,10,163),(8,11,196),(8,12,196),(14,20,196)):
        yield geometry(m,g,p,int(route_plan(m,g,p)['trios']))
if __name__=='__main__':
    a,b=traces()
    save(HERE/'activity.csv',a)
    save(HERE/'schedule.csv',b)
    save(HERE/'plans.csv',list(plans()))
