"""Project cadence changes using alternative conditional acceptance and reply deadlines."""
from cost import (evaluate,D,ASIC,price,ETA,scalar,hop,TT,RAM,pick,rows,readout,terminals,
                  save,profile,sleep,np)

def present(r,source,front,activity,kv=16,clock='on',sink='parallel',rx='both'):
    m,g,P=[int(r[k]) for k in ('model_B','groups','period')]
    p=(float(source['p_first']),float(source['p_second_given_first']))
    t,e,n,c=evaluate(r,mode=activity,front=front,p=p,kv=kv,clocks=clock,sink=sink,
                     return_trials=True,rx=rx)
    def avg(x):return x.sum()/t.sum()/ETA
    # If a batch of 512 ends early, spread the surplus time across gaps.
    # Keep all running floors, including the RX. No ramp or park savings
    # during the added time. A miss remains a miss even if the mean passes.
    group=price(activity)
    consumed=int(r['trios'])*g
    rom=consumed*3*2193*8e-9
    profile_mW=1. if front=='goal' else (
        profile(activity)['analog_idle_mW']+profile(activity)['strobe_mW']+1.2+terminals(activity,P,rx)[1])
    mem=pick(RAM/'views.csv',macro='256x128',corner=TT)
    pin=pick(RAM/'controller/limits/limits.csv',corner=TT,clk_slew_ps=100,input_slew_ps=100,q_load_fF=20)
    memory=(g+int(r['macros'])+(14 if sink=='four' else 0))*(scalar(mem,'enabled_uW')+scalar(pin,'clk_fF')*1.2**2/6)*1e-6
    floor=.10+rom/8*5/1024+memory+g*.001*(profile_mW+scalar(hop('quiet',200))+readout(m,'local')[0]+
                                       sum(x['quiet_mW'] for x in group.values()))
    out=dict(model_B=m,groups=g,period=P,layout=r['layout'],guard=r['guard'],source=source['case'],
             p1=p[0],p2_given_first=p[1],front=front,mode=activity,KV_bits=kv,clock=clock,
             sink=sink,rx=rx if front!='goal' else '',mean_passes=n.mean(),
             rate=512000/t.mean(),p05=np.quantile(512000/t,.05),input_W=avg(e),mJ_token=e.mean()/512/ETA,
             enabled_floor_W=floor/ETA,margin_mW=(1-avg(e))*1e3)
    for limit in [100,150]:
        goal=512000/limit
        end=np.maximum(goal,t)
        fee=e+floor*(end-t)
        spare=(ETA*end-fee)/n
        on_time=t<=goal
        room=np.where(on_time,spare,-np.inf)
        remaining=np.sort(room)[-int(np.ceil(.95*len(t)))]
        out.update({f'meet{limit}':int(on_time.sum()),
                    f'joint{limit}':int((on_time&(e<ETA*t)).sum()),
                    f'paced{limit}_W':fee.sum()/end.sum()/ETA,
                    f'paced{limit}_joint':int((on_time&(spare>0)).sum()),
                    f'room{limit}_mJ_per_pass95':float(remaining) if np.isfinite(remaining) else 'late'})
    return out

def experiments():
    for source in rows(D.parent/'acceptance/rates.csv'):
        for r in rows(D/'passes.csv'):
            if r['guard']!='32' or r['layout']!='ordered':continue
            if r['model_B']=='14' and source['case']!='assumption85':continue
            for f in ('predictive','goal'):
                for a in ('random','quantized'):
                    yield present(r,source,f,a)
                if int(r['period']) in (138,163,196):
                    yield present(r,source,f,'random',kv=9,clock='private')
                    if r['groups']=='56':
                        for k in ('one','four'):
                            yield present(r,source,f,'random',sink=k)
                if f=='predictive':
                    yield present(r,source,f,'random',rx='base')

if __name__=='__main__':save(D/'deadlines.csv',list(experiments()))
