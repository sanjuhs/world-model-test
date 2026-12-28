"""Build non-overlapping time slots, then check actual chained ring RTL."""
from pathlib import Path
from collections import defaultdict
from heapq import heappop, heappush
import tempfile,subprocess,argparse
from network import HERE,layout,assign,simulate

def calendar(sched,q,g):
    commands=[]
    pending=[[] for _ in range(g)]
    for k,r,i,c,local,up,b,e in sched:
        assert r<4096
        last=int(i==q-1)
        if i==0 or up==b:
            commands.append((b,0,k,r,c,e-b,-2 if i==0 else -1,last))
        else:
            pending[k].append((up,b,e,r,c,last))
    slots=1
    for k,bursts in enumerate(pending):
        free=[]
        for up,b,e,r,c,last in sorted(bursts):
            if free and free[0][0]<=up:
                _,slot=heappop(free)
            else:
                slot=len(free)
            assert up+(e-b)+2<=b
            heappush(free,(e,slot))
            slots=max(slots,len(free))
            commands.append((up,1,k,r,c,e-b,slot,0))
            commands.append((b,0,k,r,c,e-b,slot,last))
    return slots,sorted(commands)

def run(g,d,rows,q,policy,prefix=False):
    plan=layout(policy,rows,q*512,g)
    info,trace=simulate(assign(rows,q*512,g,plan,d),g,rows,len(plan[0]),offset=196,record=True,banked=True)
    slots,commands=calendar(trace,q,g)
    assert slots==max(1,info['peak_incoming_slots'])
    with tempfile.TemporaryDirectory() as tmp:
        with open(Path(tmp)/'schedule.txt','w') as f:
            print(info['cycles_end'],file=f)
            for line in commands:print(*line,file=f)
        args=[f'-Preplay.{k}={v}' for k,v in dict(G=g,DIR=d,R=rows,Q=q,SLOTS=slots).items()]
        subprocess.run(['iverilog','-g2012',*(['-DPREFIX'] if prefix else []),'-s','replay',*args,'-o','sim',HERE/'replay.sv',HERE/'hop/hop.v'],
                       cwd=tmp,check=True,timeout=30)
        text=subprocess.check_output(['vvp','sim'],cwd=tmp,text=True,timeout=180)
    expected=','.join(map(str,['PASS',g,d,rows,q,info['cycles_end'],rows*3,rows*3*(q-1),info['buffered_scalars']]))
    assert text.splitlines()[0]==expected
    print(policy,expected,flush=True)
    return ('prefix' if prefix else 'rtl')+','+policy+','+expected

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    tests=[(48,-1,4096,28,'original'),(48,1,4096,28,'original'),(72,-1,4096,28,'original'),
           (96,-1,5120,27,'original'),(48,1,4096,28,'ordered'),(72,1,4096,28,'ordered'),
           (96,1,5120,27,'ordered')]
    tests.append((48,1,48,28,'original',True))
    lines=['adder,layout,result,groups,direction,rows,sources,cycles,checked,merges,stored']
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        lines.extend(pool.map(lambda args:run(*args),tests))
    path=HERE/'replay.csv'
    output='\n'.join(lines)+'\n'
    if args.save:path.write_text(output)
    else:assert path.read_text()==output
