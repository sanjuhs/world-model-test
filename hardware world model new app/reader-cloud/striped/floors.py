"""Choose one build for three acceptance assumptions. No retuning between replies."""
from budget_strip import HERE, ROOT, pick, rows, scenario, fast, save, ref, np, ETA
SOURCES=('assumption85','eagle_sharegpt','dflash_sharegpt')
COUNT=4096

def trials():
    data=rows(HERE/'clocked.csv')
    for d in data:
        if not (d['scheme']=='choice' and d['wiring']=='nominal' and d['model_B']=='8'
                and d['mode']=='random' and d['clock']=='always' and d['case']=='fast'
                and d['phase']=='0.6' and d['source'] in SOURCES):continue
        m,g,p=ref(d).values()
        r=scenario(m,g,p)
        t,n,parts=fast(r,source=d['source'],detail=True)
        # Replace the gated idle array by full-period gear, then add the
        # entire external tree. Use a per-reply ledger independent of clock_budget.
        q=pick(HERE/'gear/power.csv',corner='tt',build='g15',mode='quiet',load_fF=5,period=138)
        tree=pick(HERE/'clock/choice.csv',sites=d['grid'],tag='nominal')
        parts['gear_idle']=32*g*t*float(q['total_mW'])*.001
        parts['source_clock']=g*t*float(tree['total_mW'])*.001
        energy=sum(parts.values())/ETA
        rate=512000/t
        watts=energy/t
        assert len(t)==COUNT and abs(energy.sum()/t.sum()-float(d['input_W']))<1e-8
        assert all(int(d[f'timely{s}'])==(rate>=s).sum() for s in (100,150))
        yield dict(groups=g,period=p,source=d['source'],use=138/p,contacts=32*g,
             grid_pct=float(d['grid_pct']),tps=512000/t.mean(),lowest_reply_tps=rate.min(),
             mean_W=energy.sum()/t.sum(),min_reply_W=watts.min(),max_reply_W=watts.max(),
             **{f'hits{s}':int((rate>=s).sum()) for s in (100,125,150)},
             subwatt=int((watts<1).sum()))

def choose(samples):
    # Maximum average input over sources is the objective, then fewer contacts.
    devices=[]
    for g,p in sorted({(r['groups'],r['period']) for r in samples}):
        a=[r for r in samples if (r['groups'],r['period'])==(g,p)]
        assert len(a)==3 and {r['source'] for r in a}==set(SOURCES)
        devices.append(dict(groups=g,period=p,use=138/p,contacts=32*g,
                        min_mean_tps=min(r['tps'] for r in a),
                        min_reply_tps=min(r['lowest_reply_tps'] for r in a),
                        max_mean_W=max(r['mean_W'] for r in a),
                        max_reply_W=max(r['max_reply_W'] for r in a),
                        **{f'hits{s}':min(r[f'hits{s}'] for r in a) for s in (100,125,150)}))
    for speed in (100,125,150):
        for need in (4056,COUNT):
            for cap in (1.,.85):
                eligible=[v for v in devices if v['use']<=cap and v['min_mean_tps']>=speed
                          and v[f'hits{speed}']>=need]
                winner=min(eligible,key=lambda v:(v['max_mean_W'],v['contacts'])) if eligible else dict.fromkeys(devices[0])
                yield dict(target=speed,required=need,issue_cap=cap,options=len(eligible),**winner)

if __name__=='__main__':
    samples=list(trials())
    save(HERE/'reply_floor.csv',samples)
    save(HERE/'options.csv',list(choose(samples)))
