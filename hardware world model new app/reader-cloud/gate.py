"""Clock gating sensitivity for a direct, unbuffered three-position verifier."""
from functools import lru_cache
from math import ceil
from itertools import product
from challenge import stress
from margins import ETA, MAC_IDLE, REFERENCE_ROM, profile
from system import rows, pick, save

def schedule(model,g):
    layers,w,f={8:(32,4096,14336),14:(48,5120,13824)}[model]
    # Synthetic projection mix, with a balancing output matrix. No embedding lookup.
    layer=[w*(w+2*1024),w*w,2*w*f,w*f]
    head=model*10**9-layers*sum(layer)
    assert head>0
    trio=g*3*4096
    trios=layers*sum(ceil(x/trio) for x in layer)+ceil(head/trio)
    padded=trios*trio/1e9
    # One wire group supplies three verifier replicas. A replica contains
    # three striped MAC engines. They must be ready together during each burst.
    core=min(3584.,g*3*.5*4096/137*.70)
    raw=model*4.25*138/136*1000/(g*64)
    weight=max(raw/.85,model*4.25*137/136*1000/(1600*8),model*3000/core)
    vec_ms=(3*w+f)*layers+w
    keep=.002*(4*layers+1)+.05+vec_ms*3*8/1e9*1000/(64*8)
    return dict(layers=layers,trios=trios,padded_B=padded,raw_ms=raw,core_GMACs=core,
                weight_ms=weight,dispatch_ms=keep,extra_ms=weight*(padded/model-1),
                early_burst_MB_group=model*4.25*125/g*max(0,1-raw/.85/weight))

@lru_cache(None)
def sleep():
    strobe=float(pick('../reader-recheck/clock/results.csv',rate=1,c_pf=.8,vio=.3,
                      lanes=32,width=32,tail=2,corner='tt',step=3)['parked_mW'])
    leakage=sum(float(x['leakage_mW']) for x in rows('idle-eco/idle.csv'))
    delay=pick('phase/restart.csv',corner='tt',step_ps=1.5,offset_pct=0,recovery_ns=0)
    saved=2*(float(delay['active_mW'])-float(delay['stopped_uW'])/1000)
    return strobe,leakage,saved

def evaluate(model,g,traffic,sync="omitted"):
    s=schedule(model,g)
    t,e,n=stress(model=model,g=g,burst=True,folds=4,util=.7,return_trials=True,draft_sync=sync)
    a=profile(traffic)
    park,leak,saved=sleep()
    raw_pJ=a['frame_pJ']+a['data_pJ']
    on=a['analog_idle_mW']+a['digital_idle_mW']+a['strobe_mW']+1.2
    local=.45+leak+a['strobe_mW']+1.2
    stop=.45+leak+park+1.2-saved
    # Replica idle is outside on/off and continues through every gap.
    # Dynamic costs below are rail mJ per pass. Remove the original 1 mW
    # group clock goal, retaining the 0.6 mW replica charge in the residual.
    def move(b,rom,wire):
        return b*4.25*(137*rom+138*wire)/136
    anchor=e*ETA-t*g*.001-n*move(model,.07,.08)
    common=.1+model*4.25*137/136/8*5/1024+g*MAC_IDLE*.001
    raw=n*s['raw_ms']
    busy=n*s['weight_ms']
    # A massless lower bound to highlight why slot count overstates savings.
    def scenarios():
        yield 'ungated',False,0,0,0.
        yield 'raw_floor',False,t-raw,0,0.
        yield 'issue_floor',False,t-busy,0,0.
        eligible=t-n*(s['weight_ms']+s['dispatch_ms'])
        assert min(eligible)>0
        yield 'goal_aligned',True,0,0,0.
        yield 'aligned',True,0,0,0.
        yield 'local',True,eligible,8,local
        for ns in (8,1000,10000,100000):
            yield 'stop',True,eligible,ns,stop
    for rom in (.070,REFERENCE_ROM):
        for mode,align,off,wake_ns,parked in scenarios():
            pad=s['padded_B']-model if align else 0.
            wakes=s['layers']+1 if wake_ns else 0
            extra=n*(int(align)*s['extra_ms']+wakes*wake_ns*1e-6)
            dur=t+extra
            # All padding is transmitted, stored and multiplied. The synthetic
            # head and padding require no additional activation vectors here.
            price=.08 if mode=='goal_aligned' else raw_pJ
            active=1. if mode=='goal_aligned' else on
            dyn=n*(move(model+pad,rom,price)+pad*3*.2)
            static=(active*dur-(active-parked)*off)*g*.001
            static+=pad*4.25*137/136/8*5/1024*dur
            rail=anchor+extra*common+dyn+static
            joules=rail/ETA/1000
            reply_W=joules*1000/dur
            yield dict(model_B=model,groups=g,traffic=traffic,sync=sync,rom_pJ=rom,policy=mode,
                       wake_ns=wake_ns,wakes_pass=wakes,wakes_reply_mean=wakes*n.mean(),
                       passes_mean=n.mean(),original_pass_ms=t.sum()/n.sum(),
                       raw_fraction=raw.sum()/t.sum(),issue_fraction=busy.sum()/t.sum(),
                       gated_fraction=1-(dur-off).sum()/dur.sum(),on_mW=active,parked_mW=parked,link_pJ_raw=price,
                       extra_B=pad,extra_reply_ms=extra.mean(),aggregate_tps=512000/dur.mean(),
                       input_W=joules.sum()*1000/dur.sum(),mJ_token=joules.mean()*1000/512,
                       both100=int(((dur<=5120)&(reply_W<1)).sum()),
                       both150=int(((dur<=512000/150)&(reply_W<1)).sum()),**s)

def sweep():
    for (m,g),traffic in product([(8,48),(8,52),(8,64),(14,96)],['random','quantized']):
        for sync in ('omitted','serial','fused'):
            yield from evaluate(m,g,traffic,sync)

if __name__=='__main__':
    save('gate.csv',list(sweep()))
