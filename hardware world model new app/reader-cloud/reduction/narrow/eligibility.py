"""Preflight an entire row, check independent prefix bounds and count sideband bits."""
from math import ceil
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'precision'))
sys.path.insert(0,str(HERE.parents[1]))
from reduce import SHAPES, ROWS, generated, scale_units, run, DOT_MIN, DOT_MAX
from system import save


def exact(dots,raw):
    """Return base and integer total in 2^-24 units, or None for fallback."""
    if len(raw)!=len(dots) or not len(raw) or len(raw)>224 or len(raw)%8:
        raise ValueError("Expected 1–28 groups of eight scalars")
    if not all(0<=s<0x7c00 for s in raw) or not all(DOT_MIN<=x<=DOT_MAX for x in dots):
        raise ValueError("Invalid scale or subtotal")
    exp=[max(int(s)>>10,1) for s in raw]
    b=min(exp)
    if max(exp)-b>5:
        return None
    chunks=[]
    for i in range(0,len(raw),8):
        partial=0
        for j in range(i,i+8):
            frac=int(raw[j])%1024+(1024 if raw[j]>=1024 else 0)
            partial+=(dots[j]*frac)<<(exp[j]-b)
            assert -(1<<35)<=partial<(1<<35)
        chunks.append(partial)
    acc=0
    for x in reversed(chunks):
        acc+=x
        assert -(1<<40)<=acc<(1<<40)
    scaled=acc<<(b-1)
    assert scaled==sum(x*scale_units(r) for x,r in zip(dots,raw))
    return b,scaled


def trials():
    for model,dim in SHAPES:
        for stress in (False,True):
            passed=matches=rounded=0
            for dots,raw in generated(dim,stress):
                out=exact(dots,raw)
                ref,integer,*_=run(dots,raw,'row41')
                rounded+=int(ref!=integer)
                if out is not None:
                    passed+=1
                    matches+=int(out[1]==integer)
            assert matches==passed
            yield dict(model_B=model,columns=dim,scale_set='outlier256' if stress else 'ordinary',
                       rows=ROWS,eligible=passed,rejected=ROWS-passed,exact=matches,
                       previous_row41_inexact=rounded)


def metadata(model,g):
    layers,w,f={8:(32,4096,14336),14:(48,5120,13824)}[model]
    parts=[(layers,r,c) for r,c in ((w+2048,w),(w,w),(2*f,w),(w,f))]
    tail=model*10**9-sum(n*r*c for n,r,c in parts)
    assert tail%w==0
    parts.append((1,tail//w,w))
    assert all(c%512==0 for _,_,c in parts)
    rows=sum(n*r for n,r,c in parts)
    trios=sum(n*ceil(ceil(r/24)*(c//512)/g) for n,r,c in parts)
    repeated=5*24*trios*g
    useful=model*10**9*17//4
    padded=trios*g*24*512*17//4
    return dict(model_B=model,groups=g,output_rows=rows,trios_per_group=trios,
                payload_bits=useful,padded_bits=padded,unique_base_bits=5*rows,
                repeated_bits=repeated,aligned_repeated_bits=128*trios*g,
                unique_pct=500*rows/useful,repeated_pct=100*repeated/padded,
                repeated_Mbps_at_150_no_reuse=repeated*150/1e6)


if __name__=='__main__':
    save(HERE/'eligibility.csv',list(trials()))
    save(HERE/'metadata.csv',[metadata(m,g) for m,g in
          [(8,g) for g in (48,56,64,72,84)]+[(14,96)]])
