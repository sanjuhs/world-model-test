"""Single-reply latency and energy, including rejected work and growing KV prefixes."""
import itertools
import numpy as np
from boundary import case
from system import save,workload
from split import CACHE,PEAK,PMIC

def sequence(groups=43,p1=.85,p2=.85,start=2048,length=512,grow=True,trials=4096,seed=534890):
    assert start>0 and length>0 and 0<=p1<=1 and 0<=p2<=1 and trials>0
    r=case(groups,p1,p2,context=start)
    # All three target positions run even when one or two tokens are discarded.
    # Precompute exact pass costs for every prefix length in the response.
    time=np.empty(length)
    energy=np.empty(length)
    kv0,att0,_=workload(8,start,3)
    for i in range(length):
        kv,att,barrier=workload(8,start+i if grow else start,3)
        time[i]=1+r['model_ms']+barrier+1000*max(kv/CACHE,att/PEAK)
        energy[i]=r['event_mJ']+(kv-kv0)*8*.5+(att-att0)*.5+time[i]*r['fixed_rail_W']
    # Dynamic programming includes truncation of the last batch. Equality for
    # token count occurs on or after the last full verification pass.
    prob=np.array([1-p1,p1*(1-p2),p1*p2])
    expected=np.zeros((length+3,3))
    for i in reversed(range(length)):
        expected[i]=[time[i],energy[i],1]+prob@expected[i+1:i+4]
    ms,mJ,count=expected[0]
    exact_rate=1000*length/ms
    exact_power=mJ/ms/PMIC
    # Independently sample the distribution of response runtimes.
    rng=np.random.default_rng(seed)
    at=np.zeros(trials,dtype=int)
    duration=np.zeros(trials)
    rail=np.zeros(trials)
    for step in range(length):
        active=at<length
        if not active.any():break
        index=at[active]
        duration[active]+=time[index]
        rail[active]+=energy[index]
        a,b=rng.random((2,len(index)))
        at[active]+=1+(a<p1)*(1+(b<p2).astype(int))
    assert np.all(at>=length)
    rate=1000*length/duration
    power=rail/duration/PMIC
    aggregate=length*trials*1000/duration.sum()
    # Deliberately wait until the response deadline if early. This optimistic
    # pacing policy pays fixed rail power during the wait and no extra events.
    deadline=1000*length/150
    deadline_power=(rail+r['fixed_rail_W']*np.maximum(0,deadline-duration))/np.maximum(deadline,duration)/PMIC
    return dict(groups=groups,data_wires=groups*32,p1=p1,p2=p2,initial_tokens=start,new_tokens=length,
        grow_KV=int(grow),passes=count,mean_ms=ms,exact_aggregate_tps=exact_rate,
        exact_input_W=exact_power,exact_mJ_token=mJ/PMIC/length,seed=seed,trials=trials,
        sampled_aggregate_tps=aggregate,rate_p05=np.quantile(rate,.05),rate_p50=np.median(rate),
        rate_p95=np.quantile(rate,.95),power_p95_W=np.quantile(power,.95),
        trials_below_watt=int((power<1).sum()),trials_at_150=int((rate>=150).sum()),
        trials_meeting_both=int(((power<1)&(rate>=150)).sum()),
        trials_paced_150_under_W=int(((duration<=deadline)&(deadline_power<1)).sum()),
        paced_150_power_p95_W=np.quantile(deadline_power,.95),
        trials_meeting_100_and_power=int(((power<1)&(rate>=100)).sum()))

def sweep():
    for g,(p,q),length,grow in itertools.product([43,44,48,52],[(.7,.7),(.85,.65),(.85,.85),(.9,.9)],
                                                  [128,512,1024],[False,True]):
        yield sequence(g,p,q,length=length,grow=grow)

if __name__=='__main__':
    result=list(sweep())
    save('sequence.csv',result)
    for r in result:
        if r['p1']==r['p2']==.85 and r['new_tokens']==512:
            print(*(round(r[k],5) for k in ('groups','grow_KV','exact_aggregate_tps','exact_input_W',
                                             'rate_p05','rate_p95','trials_meeting_both')))
