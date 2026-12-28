"""Fixed hardware test. Keep pins and clock power fixed even when drafts fail."""
from math import sqrt
from itertools import product
from split import trial, GOALS, BODY, BANKS, CACHE, PEAK, PMIC
from system import workload,save,pick,rows

def case(groups=43,accept=.85,p2=None,cache_share=True,context=2048,goal='tight',
         override_movement=None,draft_mJ=.20,draft_ms=.5,mac_pJ=.20,kv_pJ=.5,group_mW=None):
    # Dense 8B, two sequential proposals plus one continuation.
    if p2 is None: p2=accept
    p=1+accept+accept*p2
    r=trial(8,'dense',150,goal,k=2,p=accept,ctx=context,share_cache=cache_share)
    kv,attention,barrier=workload(8,context,3)
    if not cache_share: kv=3*workload(8,context)[0]
    supply_time=34000/min(groups*BODY,BANKS*136/137)
    work_time=24000/PEAK
    extra=barrier+1000*max(kv/CACHE,attention/PEAK)
    ms=2*draft_ms+extra+max(supply_time,work_time)
    rom,tx,rx,frame,_,_,attention_pJ,group,*_=GOALS[goal]
    move=override_movement if override_movement is not None else rom*137/136+(tx+rx+frame)*138/136
    if group_mW is not None: group=group_mW
    static=group*groups*.001+r['other_W']+r['standby_W']
    mJ=34*move+24*mac_pJ+kv*8*kv_pJ+attention*attention_pJ+2*draft_mJ
    watts=(static+.150*mJ/p)/PMIC
    target_throughput=p*1000/ms
    max_power_rate=(PMIC-static)*1000*p/mJ
    # Useful even for missed rate targets. Solve 1+p+p^2 >= required tokens.
    required=max(ms*.15,mJ*.15/(PMIC-static))
    return dict(groups=groups,data_wires=groups*32,context=context,goal=goal,
                acceptance1=accept,acceptance2=p2,shared_prefix=int(cache_share),movement_pJ_bit=move,
                draft_mJ=draft_mJ,draft_ms=draft_ms,MAC_pJ=mac_pJ,KV_pJ=kv_pJ,
                model_ms=max(supply_time,work_time),extra_ms=extra,pass_ms=ms,emitted=p,
                event_mJ=mJ,fixed_rail_W=static,required_W_at_150=watts,rate_ceiling=target_throughput,
                power_ceiling_tps=max_power_rate,joint_ceiling_tps=min(target_throughput,max_power_rate),
                min_equal_acceptance=max(0,(sqrt(max(0,4*required-3))-1)/2),
                extra_rail_mW_at_150=1000*PMIC*(1-watts),spare_ms_per_pass=1000*p/150-ms,
                meets=int(watts<=1 and target_throughput>=150))

def envelope():
    # Replace the reader plus ROM event only. Compute and storage leakage
    # remain at their separate targets. Bill clocked zero activity once.
    a=pick('analog/handoff.csv',name='tt_ports_long')
    d=pick('digital/results.csv',corner='tt',traffic='random',target=0)
    c=pick('digital/check/results.csv',corner='tt',traffic='random',target=0)
    h=pick('rom/headers.csv',temp_C=85,stack=2,parallel=640,virtual_pF=10)
    m=float(h['read_pJ'])/64*137/136
    raw_idle=float(pick('analog/idle.csv',name='tt_idle')['total_fJ'])
    digital_idle=sum(float(x['total_mW']) for x in rows('idle-eco/idle.csv'))
    wire=(float(a['total_fJ'])-raw_idle)*.001*138/136
    digital=(float(d['total_mW'])+float(c['total_mW'])-digital_idle)/64*138/136
    forwarded=pick('../reader-recheck/clock/results.csv',rate=1,c_pf=.8,vio=.3,lanes=32,width=32,tail=2,corner='tt',step=3)
    overhead=4+float(forwarded['total_mW'])+raw_idle*.064
    options={'objectives':{},'no_prefix_reuse':dict(cache_share=False),
             'context_8k':dict(context=8192),'second_acceptance_lower':dict(p2=.65),
             'draft_energy_x3':dict(draft_mJ=.6),'draft_time_x2':dict(draft_ms=1.),
             'MAC_x1.25':dict(mac_pJ=.25),'KV_x2':dict(kv_pJ=1.),
             'macro_only_plus_target_link':dict(override_movement=m+.08*138/136),
             'macro_and_wire_free_framing':dict(override_movement=m+wire,group_mW=overhead),
             'clocked_55nm_transfer':dict(override_movement=m+wire+digital,group_mW=overhead+digital_idle)}
    for g,p in product([16,43,48,52,64],[.4,.55,.7,.8,.825,.85,.9,.95,1]):
        for tag,kw in options.items():
            yield dict(test=tag,**case(g,p,**kw))

if __name__=='__main__':
    table=list(envelope())
    save('boundary.csv',table)
    for r in table:
        if r['groups']==43 and r['acceptance1']==.85:
            print(r['test'],*(round(r[k],5) for k in ['required_W_at_150','rate_ceiling','joint_ceiling_tps','min_equal_acceptance','spare_ms_per_pass','extra_rail_mW_at_150']))
