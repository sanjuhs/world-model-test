"""Two-proposal process compatible with arithmetic/account.py's sequence masks."""
from functools import lru_cache
import numpy as np

def rates(pair):
    first,conditional=pair
    assert 0<=first<=1 and 0<=conditional<=1
    spread=min(.4,first,4*(1-first))
    return first,conditional,spread

@lru_cache(maxsize=3)
def simulate(pair,seed=5443):
    first,conditional,spread=rates(pair)
    rng=np.random.default_rng(seed)
    at=np.zeros(4096,int)
    difficult=rng.random(4096)<.2
    pending=np.zeros(4096,bool)
    used=np.zeros((2,4096,512),bool)
    firsts=both=0
    for _ in range(512):
        j=np.flatnonzero(at<512)
        if not len(j):break
        used[0,j,at[j]]=True
        used[1,j,at[j]]=pending[j]
        r1,r2,state=rng.random((3,len(j)))
        ok=r1<(first+np.where(difficult[j],-spread,spread/4))
        pending[j]=ok&(r2<conditional)
        firsts+=int(ok.sum())
        both+=int(pending[j].sum())
        at[j]+=1+ok.astype(int)+pending[j].astype(int)
        difficult[j]=state<np.where(difficult[j],.9,.025)
    visits=int(used[0].sum())
    assert 512<=at.min()<=at.max()<=514
    assert at.sum()==visits+firsts+both
    assert used[1].sum()==both-pending.sum()
    return used,dict(visits=visits,first=firsts,both=both,due=int(used[1].sum()),
                     overshoot=int((at-512).sum()))

def sequences(pair,seed=5443):
    """pair is (P(first), P(second | first))."""
    return simulate(tuple(pair),seed)[0]

def exact(pair):
    """Independent forward recurrence for completion at or beyond 512 tokens."""
    p,s,delta=rates(pair)
    # States are easy and difficult. Rows give the next state distribution.
    transitions=np.array([[.975,.025],[.1,.9]])
    a=np.array([p+delta/4,p-delta])
    position=np.zeros((515,2))
    position[0]=(.8,.2)
    catch=0.
    for k in range(512):
        for step,chance in enumerate([1-a,a*(1-s),a*s],1):
            w=position[k]*chance
            position[k+step]+=w@transitions
            if step==3 and k+step<512:catch+=w.sum()
    assert abs(position[512:].sum()-1)<1e-11
    return float(position[:512].sum()),float(catch)
