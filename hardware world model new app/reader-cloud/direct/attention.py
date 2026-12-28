"""Decouple attention issue utilization from the weight interface. Energies are unchanged per event."""
from estimate import HERE,player,service,rows,save,np

def experiment(m,g,p,start,overlap):
    q,_,_,load,full,t=service(m,g,p,overlap,start,16,1.)
    # Time available to local compute after the dense pass, drains and dispatch.
    base=t-(np.maximum(load,full) if overlap else load+full)
    room=100-base if overlap else 100-base-load
    # Local attention capacity stays below the 2,000 GMAC/s cap in this sweep.
    assert g*3*4096/(137*6*4)<2000
    feasible=np.all(room>0) and (not overlap or np.all(load<=room))
    threshold=float(max(full/room)) if feasible else None
    for u in (None,.70,.85,1.):
        r=player(m,g,p,start=start,overlap=overlap,attention_util=u)
        z=player(m,g,p,'quantized',start=start,overlap=overlap,attention_util=u)
        duration=service(m,g,p,overlap,start,16,u)[-1]
        finish=0
        hits=0
        for k,d in enumerate(duration):
            finish=max(k*100.,finish)+d
            hits+=finish<=(k+1)*100
        assert hits==r['deadline_hits'] and abs(512000/max(51200,finish)-r['paced_tps'])<1e-9
        yield dict(model_B=m,groups=g,period=p,context=start,overlap=int(overlap),
                   policy='linked' if u is None else 'independent',util=137/p if u is None else u,
                   min_util_for_all=threshold if threshold is not None else 'blocked',
                   att_mean_ms=r['attention_ms'],dense_ms=r['dense_ms'],worst_ms=r['worst_ms'],
                   FIFO_hits=hits,fast_tps=r['fast_tps'],paced_tps=r['paced_tps'],
                   quantized_W=z['input_W'],random_W=r['input_W'],meets_both=r['all_10_under1'])

def sweep():
    for row in rows(HERE/'route/passes.csv'):
        if int(row['positions'])!=1:continue
        for start in (2048,4096):
            for overlap in (True,False):
                yield from experiment(*(int(row[k]) for k in ('model_B','groups','period')),start,overlap)
def compact():
    # Integer boundaries nearest the 85% wire target plus extra guard.
    for g in (8,9,10,11,12):
        for p in (163,165,168,175,180,190,196):
            q=service(8,g,p,False,2048,16,1.)[0]
            for overlap in (True,False):
                for r in experiment(8,g,p,2048,overlap):
                    if r['policy']=='linked':continue
                    yield dict(**r,wire_util=138/p,macros=int(q['activation_macros']),
                               trios=int(q['trios']),sinks=int(q['sink_ports']),
                               dense_guard=int(q['guard_margin']))

if __name__=='__main__':
    save(HERE/'attention.csv',list(sweep()))
    save(HERE/'compact.csv',list(compact()))
