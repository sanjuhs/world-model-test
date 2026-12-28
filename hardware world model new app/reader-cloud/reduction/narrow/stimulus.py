"""Paired full and reduced inputs, plus legal bounds and deliberate failures."""
from pathlib import Path
import csv
import random
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fold'))
from cases import MODES, signed, scenario

ADDED=('varied','span5','span6','below','base0','base31','last_bad')
NAMES=(*MODES,*ADDED)
WAVES=('quiet','random','quantized','varied')


def inherited(name):
    rows,start,stats=scenario(name)
    valid=[r[8] for r in rows if r[6] and not r[10]]
    bases=[min(valid[j::8],default=1) for j in range(8)]
    pos=out=0
    trace=[]
    for r in rows:
        b=bases[pos%8] if r[6] and pos%64<8 else 0
        shift=bases[out%8]-1 if r[11] else 0
        if r[11]:
            assert signed(r[13],65)%(1<<shift)==0
        trace.append((*r,b,shift))
        pos+=int(r[6] and not r[10])
        out+=r[11]
    return trace,start,stats


def custom(name,full):
    rng=random.Random(11241)
    template,start,_=scenario('random')
    if name!='varied':
        template=[(0,)*6+(1,)]*192+[(0,)*7]*20
        start=0
    events=[]
    pending={}
    fault=seen=commits=out=0
    for t,r in enumerate(template):
        valid=r[6]
        i=seen%64
        row=i%8
        last=int(valid and i==63)
        base=0
        if valid:
            if i==0:
                bases=[rng.randint(1,25) for _ in range(8)]
                acc=[0]*8
            b=bases[row]
            exp=b+(rng.randint(0,5) if name=='varied' else 5)
            if name=='varied':
                dot=sum(rng.randrange(-8,8)*rng.randrange(-128,128) for _ in range(64))
                value=dot*rng.randrange(1024,2048)
            else:
                value=(65536 if row%2==0 else -65024)*2047
            base=b if i<8 else 0
            if seen==64:
                if name=='base0': base=0
                if name=='base31': base=31
                if name=='below':
                    base=19
                    exp=18
            if (seen==72 and name=='span6') or (seen==127 and name=='last_bad'):
                exp=b+6
                assert exp<=30
            # Full integer accumulation is the oracle, independent of shifter width.
            acc[row]+=value << (exp-1)
            if not full and ((i<8 and not 1<=base<=30) or not 0<=exp-(base if i<8 else b)<=5):
                fault=1
            if last and not fault:
                commits+=1
                for k,total in enumerate(acc):
                    assert -(1<<59)<=total<(1<<59)
                    pending[t+6+k]=(total,bases[k]-1)
            seen+=1
        else:
            exp=value=0
        ready=int(t in pending)
        total,shift=pending.get(t,(0,0))
        out+=ready
        events.append((0,0,0,0,0,0,valid,value&((1<<29)-1),exp,last,
                       fault,ready,int(ready and out%8==0),total&((1<<65)-1),base,shift))
    assert commits==len(pending)//8 and out==len(pending)
    assert bool(fault)==(not full and name not in ('span5','varied'))
    return events,start,dict(mode=name,integrated=0,cycles=len(events),commits=commits,
                             outputs=out,fault=fault)


def generate(name,full=False):
    return inherited(name) if name in MODES else custom(name,full)


if __name__=='__main__':
    summaries=[]
    for name in NAMES:
        trace,start,stats=generate(name,'--full' in sys.argv)
        summaries.append(stats)
        with open(name+'.hex','w') as f:
            print(len(trace),stats['integrated'],start,file=f)
            for row in trace:
                print(' '.join(format(x,'x') for x in row),file=f)
    with open('cases.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summaries[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(summaries)
