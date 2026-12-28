"""New independent stress model for fixed hardware with explicit draft and fanout costs."""
from itertools import product
import numpy as np
from system import save

# Process-independent objectives, no feature-size multipliers.
def stress(model=8,g=43,replicas=3,p=.85,p2=None,draft=100,clock=.3,txeff=.90,
           start=2048,length=512,burst=False,limit=150,trials=4096,seed=5443,folds=1,util=1.,continuous=False,return_trials=False,
           kv_reads=1,kv_GBs=256,kv_pJ=.50,draft_sync='omitted',return_counts=False):
    if draft_sync not in ('omitted','serial','fused'):
        raise ValueError('invalid draft synchronization policy')
    if kv_reads not in (1,2,3) or kv_GBs<=0 or kv_pJ<0:
        raise ValueError('invalid KV traffic, bandwidth or energy')
    if p2 is None: p2=p
    layers,width,ffn={8:(32,4096,14336),14:(48,5120,13824)}[model]
    dl,dw={100:(8,768),200:(12,1024)}[draft]
    # 2 draft steps, three positions evaluated in the target.
    # Units are Gbit, GMAC, ms, mJ, mW and W. Gbit x pJ = mJ.
    n=3
    token=start+np.arange(length)
    body=model*4.25
    wire=body*138/136
    stored=body*137/136
    wire_rate=64*g*.85
    # Fewer than 3 replicas require keeping one weight vector stable across
    # multiple issue periods. Include the wasted slot when only two fit.
    issues=(n+replicas-1)//replicas
    group_rate=.5*4096/137
    core=min(3584.,g*replicas*group_rate*util)
    syst_ms=max(1000*wire*issues/wire_rate,1000*stored/(1600*8),
                1000*model*n/core)
    # Reread only the old prefix. Forward the three new positions locally.
    kv=2*layers*1024*16*(kv_reads*token+n)/1e9
    att=2*width*layers*(n*token+n*(n+1)/2)/1e9
    other_ms=np.maximum(kv/(kv_GBs*8),att*folds/core)*1000+.002*(4*layers+1)
    # Draft reads a separate W4 image and its own GQA cache for each proposal.
    # 128 GB/s shared draft memory port, 512 GMAC/s, 20 us dispatch per draft.
    dbits=draft*.00425
    dkv=2*dl*256*16*(2*token+3)/1e9
    datt=2*dl*dw*(2*token+3)/1e9
    doperations=2*draft/1000+datt
    dmemory=2*dbits+dkv
    d_ms=.04+1000*np.maximum(dmemory/(128*8),doperations/512)
    d_mJ=dmemory*.50+doperations*.20+.04
    # Eight-bit input vectors for four projection groups. One source read,
    # replicas at each group. No second reduction energy beyond the MAC fee.
    vectors=((3*width+ffn)*layers+width)*n*8/1e9
    extra_ms=1000*vectors/(64*8)+.05
    extra_mJ=vectors*(.5+.1*g)+.05
    # Pay 0.3 mW for each additional issue bank plus 1 mW per group,
    # and price the TX separately to avoid charging conversion twice.
    fixed=.1+stored/8*5/1024+g*(1+clock*(replicas-1))/1000
    pass_ms=syst_ms+other_ms+d_ms+extra_ms
    tx=wire*.03
    rail_mJ=stored*.07+wire*(.03+.02)+model*n*.20+kv*kv_pJ+att*max(.5,folds*.20)+d_mJ+extra_mJ
    input_mJ=rail_mJ/.90+tx/txeff+fixed/.90*pass_ms
    # The original two-step trace remains reproducible as 'omitted'.
    # With two accepted proposals, process the uncached second proposal
    # before (serial) or together with (fused) the bonus token next round.
    if draft_sync!='omitted':
        catch_ms,catch_mJ=catchup(token,draft,dl,dw,draft_sync)
    # Repeated rejection bursts use a persistent two-state sequence with
    # stationary 20% difficult passes. Preserve both conditional means by
    # modulating only proposal 1. p2 is independent given acceptance of p1.
    rng=np.random.default_rng(seed)
    at=np.zeros(trials,dtype=int)
    hard=rng.random(trials)<.2
    delta=min(.40,p,4*(1-p))
    elapsed=np.zeros(trials)
    energy=np.zeros(trials)
    passes=np.zeros(trials,dtype=int)
    pending=np.zeros(trials,dtype=bool)
    count=np.zeros(trials,dtype=int)
    for _ in range(length):
        live=at<length
        if not live.any():break
        index=at[live]
        a,b,c=rng.random((3,len(index)))
        prob=p+np.where(hard[live],-delta,delta/4) if burst else p
        if draft_sync!='omitted' or return_counts:
            due=pending[live]
            count[live]+=due
            if draft_sync!='omitted':
                delay=catch_ms[index]*due
                elapsed[live]+=delay
                energy[live]+=(catch_mJ[index]*due+fixed*delay)/.90
            pending[live]=(a<prob)&(b<p2)
        at[live]+=1+(a<prob)*(1+(b<p2).astype(int))
        hard[live]=c<np.where(hard[live],.9,.025)
        elapsed[live]+=pass_ms[index]
        energy[live]+=input_mJ[index]
        passes[live]+=1
    assert np.all(at>=length)
    deadline=1000*length/limit
    if return_counts:
        return elapsed, energy, passes, count
    if return_trials:
        return elapsed, energy, passes
    # Grant ideal slack pacing to the requested average. Pay clocked idle.
    paced=energy+fixed/.90*np.maximum(0,deadline-elapsed)
    ready=elapsed<=deadline
    meets=ready & (paced<deadline)
    rate=1000*length/elapsed
    more={}
    if continuous:
        full_W=energy/elapsed
        more=dict(attention_slots=folds,utilization=util,attention_pJ=max(.5,folds*.2),
                  unpaced_min_W=full_W.min(),unpaced_max_W=full_W.max(),
                  unpaced_both=int((ready & (full_W<1)).sum()),
                  both_fraction=float((ready & (full_W<1)).mean()))
    return dict(model_B=model,groups=g,data_pins=g*32,replicas=replicas,p1=p,p2=p2,
                draft_M=draft,extra_clock_mW=clock,TX_eff=txeff,context=start,new_tokens=length,
                rejection_bursts=int(burst),target_tps=limit,trials=trials,seed=seed,
                issue_slots=issues,core_GMACs=core,weight_ms=syst_ms,
                draft_start_ms=d_ms[0],draft_start_mJ=d_mJ[0],activation_misc_mJ=extra_mJ,
                start_pass_ms=pass_ms[0],start_input_mJ=input_mJ[0],fixed_input_W=fixed/.90,
                passes_mean=passes.mean(),aggregate_tps=1000*length/elapsed.mean(),
                tps_p05=np.quantile(rate,.05),tps_p95=np.quantile(rate,.95),
                full_input_W=energy.sum()/elapsed.sum(),mean_mJ_token=energy.mean()/length,
                paced_input_W=paced.sum()/np.maximum(elapsed,deadline).sum(),
                hit_rate=int(ready.sum()),hit_both=int(meets.sum()),fraction=meets.mean(),**more)

def catchup(token,draft,dl,dw,mode):
    # token = prefix length before the latest committed input. The missing
    # penultimate position attends to token keys (own key included).
    ops=draft/1000+2*dl*dw*token/1e9
    mem=draft*.00425+2*dl*256*16*token/1e9
    if mode=='serial':
        return .02+1000*np.maximum(mem/1024,ops/512),.02+mem*.50+ops*.20
    if mode!='fused':
        raise ValueError('need serial or fused')
    # The first normal step prices a read of token existing entries and
    # one append. Instead read token-1 entries and append two, at equal
    # byte count. Both queries share the same weight read and dispatch.
    usual_ops=draft/1000+2*dl*dw*(token+1)/1e9
    usual_mem=draft*.00425+2*dl*256*16*(token+1)/1e9
    before=np.maximum(usual_mem/1024,usual_ops/512)
    after=np.maximum(usual_mem/1024,(ops+usual_ops)/512)
    return 1000*(after-before),ops*.20

def cases():
    for m in [8,14]:
        for g,p in product(([28,32,36,40,43,48,52] if m==8 else [64,96]),[.70,.85,.90,.95]):
            for target in [100,125,150]:
                for burst in (False,True):
                    yield stress(model=m,g=g,p=p,burst=burst,limit=target)
    for changes in [dict(replicas=1),dict(replicas=2),dict(p2=.65),dict(start=8192),
                    dict(draft=200),dict(clock=0),dict(txeff=.60),dict(clock=.6)]:
        yield stress(**changes)

if __name__=='__main__':
    save('challenge.csv',list(cases()))
