"""Reprice the exact accepted sequences with the missing draft work."""
from itertools import product
from challenge import stress
from system import save

def sweep():
    designs=[(8,48),(8,52),(8,64),(14,96)]
    for (m,g),size,p,start,sync in product(designs,[100,200],[.70,.85,.95],[2048,8192],
                                         ['omitted','serial','fused']):
        t,e,n,c=stress(model=m,g=g,draft=size,p=p,start=start,burst=True,folds=4,
                       util=.7,draft_sync=sync,return_counts=True)
        yield dict(model_B=m,groups=g,draft_M=size,p=p,start=start,policy=sync,
                   passes=n.mean(),nonfinal_pairs=c.mean(),
                   draft_forwards=(2*n+(sync!='omitted')*c).mean(),
                   draft_weight_passes=(2*n+(sync=='serial')*c).mean(),
                   aggregate_tps=512000/t.mean(),input_W=e.sum()/t.sum(),
                   mJ_token=e.mean()/512,
                   **{f'both{r}':int(((t<=512000/r)&(e<t)).sum()) for r in (100,125,150)})

if __name__=='__main__':
    save('draft.csv',list(sweep()))
