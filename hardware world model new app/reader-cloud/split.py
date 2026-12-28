"""Inverse design for a storage-only disc. Coefficients are goals, not process fits."""
import itertools,math,random
from collections import Counter
from functools import lru_cache
from system import save,workload

# ROM read including local distribution, disc TX, player RX, framing/check,
# MAC including scales/handoff/reduction, KV, attention (all pJ). Then mW per
# group (timing/idle), nW/KiB storage, mW background, mJ/draft, ms/draft.
GOALS={
    'tight':   (.070,.030,.030,.020,.20,.50,.5,1.0,5,100,.2,.50),
    'relaxed': (.150,.060,.060,.040,.50,2.0,1.,2.5,12,160,.6,1.00),
    'stress':  (.300,.085,.085,.060,1.0,4.0,2.,4.6,25,200,1.2,1.50)}
FIELDS='ROM_pJ TX_pJ RX_pJ framing_pJ MAC_pJ KV_pJ attention_pJ group_mW static_nW_KiB base_mW draft_mJ draft_ms'.split()
BODY=64*136/138*.85 # Gb/s per group after scheduling guard and trailer
BANKS=1600*8 # Gb/s effective weight path
PEAK=5120*.70 # effective GMAC/s
CACHE=256 # effective GB/s
PMIC=.9

@lru_cache(None)
def distribution(model,mode,k,rho):
    if mode=='dense': return ((model,1.),)
    experts=int((model-.5)/1.5)
    # Fix position 0 to expert 0 by symmetry. Each further position copies
    # that first route with probability rho, else samples uniformly.
    prob=[(1-rho)/experts]*experts
    prob[0]+=rho
    d=Counter()
    for next_ids in itertools.product(range(experts),repeat=k):
        d[.5+1.5*len({0,*next_ids})]+=math.prod(prob[i] for i in next_ids)
    assert abs(sum(d.values())-1)<1e-10
    return tuple(sorted(d.items()))

def trial(model,mode,tps,goal='tight',bits=4,k=0,p=0.,rho=0.,ctx=2048,kvbits=16,
          draft_cost=None,share_cache=True):
    rom,tx,rx,frame,mac,kvc,att,group,leak,base,dj,dm=GOALS[goal]
    if draft_cost is not None: dj=draft_cost
    n=k+1
    accepted=sum(p**i for i in range(n))
    passes=tps/accepted
    active=model if mode=='dense' else 2
    dist=distribution(model,mode,k,rho)
    union=sum(x*q for x,q in dist)
    useful=union*(bits+.25)
    kv,attention,barrier=workload(model,ctx,n,kvbits)
    if not share_cache: kv=workload(model,ctx,1,kvbits)[0]*n
    aux=k*dm+barrier+1000*max(kv/CACHE,attention/PEAK)
    # Each layer executes serially. Within it a single streamed copy of a
    # distinct expert can fan out to every query that uses it. Average the
    # maximum service time, not the maximum of the average demands.
    def rate(g):
        bw=min(BANKS*136/137,g*BODY)
        core=active*n/PEAK
        dense_ms=1000*sum(q*max(x*(bits+.25)/bw,core) for x,q in dist)
        return accepted*1000/(aux+dense_ms)
    lo,hi=0,math.ceil(BANKS/BODY)
    while hi-lo>1:
        mid=(lo+hi)//2
        if rate(mid)>=tps: hi=mid
        else: lo=mid
    g=hi
    scale=137/136 # precomputed trailer
    payload=passes*useful
    cap=model*(bits+.25)/8*scale
    stored_bits=payload*scale
    line_bits=payload*138/136
    # Continuous per-group overhead charged once. Coefficients above are
    # incremental. Wake events are folded into the ROM read coefficient.
    parts=dict(ROM_W=rom*stored_bits*.001,TX_W=tx*line_bits*.001,RX_W=rx*line_bits*.001,
               framing_W=frame*line_bits*.001,clock_idle_W=group*g*.001,
               dense_MAC_W=passes*n*active*mac*.001,KV_W=passes*kv*8*kvc*.001,
               attention_W=passes*attention*att*.001,standby_W=cap*leak/1024,
               other_W=base*.001,draft_W=k*passes*dj*.001)
    rails=sum(parts.values())
    # One-at-a-time ceilings. Negative values mean other loads alone exceed budget.
    slack=PMIC-rails
    transfer=parts['TX_W']+parts['RX_W']+parts['framing_W']+parts['ROM_W']
    return dict(model_B=model,route=mode,active_B=active,W=bits,tps=tps,context=ctx,KV_bits=kvbits,
        goal=goal,drafts=k,acceptance=p,copy_first=rho,prefix_shared=int(share_cache),draft_mJ=dj,
        emitted_per_pass=accepted,union_B=union,weights_B_per_output=union/accepted,body_Gbps=payload,
        physical_Gbps=line_bits,MAC_G_per_s=active*n*passes,KV_GB_pass=kv,storage_GB=cap,
        area28_mm2=cap*1000/1.308,groups=g,data_pins=g*32,scheduled_tps=rate(g),at_512_tps=rate(16),
        feasible_rate=int(rate(g)>=tps),**parts,input_W=rails/PMIC,mJ_output=1000*rails/PMIC/tps,
        remaining_rail_W=slack,max_movement_pJ_body_bit=1000*(slack+transfer)/payload,
        max_MAC_pJ=mac+1000*slack/(passes*n*active),max_KV_pJ=kvc+1000*slack/(passes*kv*8),
        meets_both_if_assumed=int(rate(g)>=tps and slack>=0))

def templates():
    for model,mode,tps,goal,ctx in itertools.product([8,14],['dense','top1'],[10,100,150],GOALS,[2048,8192]):
        for bits,kvbits in [(4,16),(4,8),(2,8)]:
            for k,p,copy in [(0,0,0),(2,.7,0),(2,.9,0)]+([(2,.7,.8),(2,.9,.8)] if mode=='top1' else []):
                yield trial(model,mode,tps,goal,bits,k,p,copy,ctx,kvbits)

def sensitivity():
    for model,mode in itertools.product([8,14],['dense','top1']):
        baseline=trial(model,mode,150)
        for p,rho,dj,share in itertools.product([.4,.55,.7,.85,.95],
                    ([0,.4,.8,1] if mode=='top1' else [0]),[.05,.2,.6],[True,False]):
            r=trial(model,mode,150,k=2,p=p,rho=rho,draft_cost=dj,share_cache=share)
            yield dict(**r,delta_vs_no_draft_W=r['input_W']-baseline['input_W'],
                break_even_mJ_draft=dj+(baseline['input_W']-r['input_W'])*PMIC*1000*r['emitted_per_pass']/300)

def replay():
    # Independent reference with explicit per-layer routing and early rejection.
    rng=random.Random(520261228)
    for model,rho,p in itertools.product([8,14],[0,.8],[.4,.7,.9]):
        layers=32 if model==8 else 48
        experts=int((model-.5)/1.5)
        target=trial(model,'top1',150,k=2,rho=rho,p=p)
        emitted=distinct=0
        reps=4096
        for _ in range(reps):
            emitted+=1
            for _ in range(2):
                if rng.random()>=p: break
                emitted+=1
            for _ in range(layers):
                first=rng.randrange(experts)
                active={first}
                for _ in range(2):
                    active.add(first if rng.random()<rho else rng.randrange(experts))
                distinct+=len(active)
        estimate=(.5*reps+distinct/layers*1.5)/emitted
        yield dict(model_B=model,rho=rho,p=p,passes=reps,emitted=emitted,
                   sampled_B_output=estimate,exact_B_output=target['weights_B_per_output'],
                   rel_error=estimate/target['weights_B_per_output']-1)

if __name__=='__main__':
    save('goals.csv',[dict(goal=k,**dict(zip(FIELDS,v,strict=True))) for k,v in GOALS.items()])
    save('split.csv',list(templates()))
    save('speculation.csv',list(sensitivity()))
    save('routing.csv',list(replay()))
    for m,mode in itertools.product([8,14],['dense','top1']):
        for k,p,rho in [(0,0,0),(2,.7,0),(2,.7,.8)]:
            if mode=='dense' and rho: continue
            r=trial(m,mode,150,k=k,p=p,rho=rho)
            print(m,mode,k,rho,*(round(r[key],4) for key in ['body_Gbps','groups','at_512_tps','input_W','max_movement_pJ_body_bit']))
