"""Bound memory costs by including a specified, powered wait after early replies."""
from resident import B,KEPT,NEED,TOKENS,D,np
from functools import lru_cache

@lru_cache(None)
def retained_idle(g,m,banks,mode):
    # Power in W on the rails with all local clocks still enabled. No resident
    # weight store here. All tariffs for it apply in a separate term.
    mem=B.pick(B.RAM/'views.csv',macro='256x128',corner=B.TT)
    pin=B.pick(B.RAM/'controller/limits/limits.csv',corner=B.TT,clk_slew_ps=100,
               input_slew_ps=100,q_load_fF=20)
    sram=(g+banks)*(float(mem['enabled_uW'])+float(pin['clk_fF'])*1.2**2/6)*1e-6
    logic=sum(v['quiet_mW'] for v in B.price(mode).values())
    ring=B.scalar(B.hop('quiet',200))
    return .10+sram+g*.001*(B.readout(m,'local')[0]+logic+ring)

def limit(room,bits,eligible):
    if eligible.sum()<NEED:return None
    bound=float(np.sort((room/bits)[eligible])[-NEED])
    return bound if bound>0 else None

def assess(r,source,mode,profile):
    m,g,p=B.ref(r).values()
    kv,stop={'original':(16,'on'),'narrow':(9,'private')}[profile]
    t,_,n,c=B.integrate(r,mode=mode,source=source,pattern='encoded',clocks=stop,kv=kv,details=True)
    e=sum(c[k] for k in KEPT)
    bg=retained_idle(g,m,int(r['macros']),mode)
    cap=B.pick(B.ROM/'capacity.csv',**B.ref(r),packing='dense')
    bits=n*int(cap['read_B'])*8e-9
    assert 0<bg<B.ETA
    for speed in (100,150):
        # A one-token/s reserve prevents late replies from dragging the
        # aggregate below target merely because all other runs stop exactly there.
        window=1000*TOKENS/(speed+1)
        deadline=t<=1000*TOKENS/speed
        elapsed=np.maximum(t,window)
        work=e+(elapsed-t)*bg
        for leakage,load in ((0,0),(50,0),(50,.1)):
            # Leakage in rail mW. Insertion joules measured at the input.
            extra=leakage*elapsed*.001+B.ETA*1000*load
            slack=B.ETA*elapsed-work-extra
            prior=B.ETA*t-e-leakage*t*.001-B.ETA*1000*load
            lim=limit(slack,bits,deadline)
            mean=slack.sum()/bits.sum()
            ceiling=min(lim,mean) if lim and mean>0 else None
            def watts(fj):
                return (work+extra+bits*fj*.001).sum()/(B.ETA*elapsed.sum())
            if lim is not None:
                assert ((deadline)&(slack>(lim-1e-8)*bits)).sum()>=NEED
                assert ((deadline)&(slack>(lim+1e-8)*bits)).sum()<NEED
            assert np.all((slack-prior)>=-1e-8)
            yield dict(model_B=m,groups=g,period=p,source=source,mode=mode,profile=profile,
                target=speed,pace_target=speed+1,wire_use=138/p,static_rail_mW=leakage,load_J=load,
                powered_idle_W=bg/B.ETA,unpaced_tps=512000/t.mean(),timely=int(deadline.sum()),
                paced_tps=512000/elapsed.mean(),min_W=watts(0),
                wait_ms=(elapsed-t).mean(),
                extra_idle_mJ_token=((elapsed-t)*(bg+leakage*.001)).mean()/(B.ETA*TOKENS),
                paced_mean_limit_pJ_bit=mean,original_99=limit(prior,bits,deadline),
                paced_99=lim,combined_limit_pJ_bit=ceiling,peak_GBs=8*g,
                mean_GBs=125*bits.sum()/elapsed.sum(),
                **{f'input_W_{a}_fJ':watts(a) for a in (25,50,100,150)},
                **{f'joint_{a}_fJ':int((deadline&(slack>bits*a/1000)).sum()) for a in (25,50,100,150)})

def generate():
    for r in B.cases():
        for source in (('assumption85','eagle_sharegpt','dflash_sharegpt')
                       if int(r['model_B'])==8 else ('assumption85',)):
            for mode in ('random','quantized'):
                for profile in ('original','narrow'):
                    yield from assess(r,source,mode,profile)

def best(data):
    grouped={}
    for row in data:
        if not row['combined_limit_pJ_bit'] or row['paced_tps']<row['target']:continue
        for limit_wire in (1.,.85):
            if row['wire_use']>limit_wire: continue
            key=tuple(row[k] for k in ('model_B','source','mode','profile','target',
                                         'static_rail_mW','load_J'))+(limit_wire,)
            if key not in grouped or row['combined_limit_pJ_bit']>grouped[key]['combined_limit_pJ_bit']:
                grouped[key]=dict(**row,wire_cap=limit_wire)
    return list(grouped.values())

if __name__=='__main__':
    data=list(generate())
    B.save(D/'pace.csv',data)
    B.save(D/'best.csv',best(data))
