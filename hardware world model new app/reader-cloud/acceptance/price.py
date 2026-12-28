"""Hold the draft proxy fixed and vary only prefix probabilities."""
import sys
import numpy as np
from prefixes import sequences,simulate,exact
from evidence import archive,rows,HERE

sys.path.insert(0,str(HERE.parent/'arithmetic'))
import account as ac

def sweep():
    assert np.array_equal(ac.sequences(.85),sequences((.85,.85)))
    cases=[]
    samples=[]
    for row in rows()[0]:
        name=row['case']
        p=(row['p_first'],row['p_second_given_first'])
        masks,stats=simulate(p)
        assert np.array_equal(masks,ac.sequences(p))
        visits=masks[0].sum(axis=1)
        due=masks[1].sum(axis=1)
        n,catch=exact(p)
        assert abs(visits.mean()-n)<5*visits.std()/64+1e-8
        assert abs(due.mean()-catch)<5*due.std()/64+1e-8
        samples.append(dict(case=name,replies=4096,seed=5443,**stats,mean_passes=float(visits.mean()),
            exact_passes=n,mean_due=float(due.mean()),exact_due=catch,
            empirical_p_first=stats['first']/stats['visits'],
            empirical_p_second_given_first=stats['both']/stats['first'],
            tokens_per_pass=float(512/visits.mean())))
        for g in (48,56,64,72,84):
            for mode in ('goal','quantized','random'):
                t,rail,n,parts=ac.account(8,g,mode,p=p,return_trials=True)
                assert np.array_equal(n,visits)
                en=rail/ac.ETA
                total=n.sum()
                room=ac.ETA*t.sum()-rail.sum()
                calls=2.+due.sum()/total
                # Marginal weight-only sensitivities for a serial proxy. No change in acceptance.
                extra_mJ_per_M=.001*(4.25*.5+.2)*calls
                extra_ms_per_M=4.25/1024*calls
                cases.append(dict(case=name,model_B=8,period=196,groups=g,mode=mode,clocks='on',
                    passes=float(n.mean()),tokens_per_pass=float(512/n.mean()),tps=float(512000/t.mean()),
                    p05_tps=float(np.quantile(512000/t,.05)),input_W=float(en.sum()/t.sum()),
                    mJ_token=float(en.mean()/512),
                    deadline100=int((t<=5120).sum()),deadline150=int((t<=512000/150).sum()),
                    both100=int(((t<=5120)&(rail<ac.ETA*t)).sum()),
                    both150=int(((t<=512000/150)&(rail<ac.ETA*t)).sum()),
                    ms_pass=float(t.sum()/total),draft_rail_mJ_pass=float(parts['draft'].sum()/total),
                    extra_rail_mJ_pass_to_1W=float(room/total),
                    added_M_fixed_duration_1W=float(room/total/extra_mJ_per_M),
                    added_M_latency_100=float((5120-t.mean())/n.mean()/extra_ms_per_M),
                    extra_ms_pass_to_100=float((5120-t.mean())/n.mean()),
                    extra_ms_pass_to_150=float((512000/150-t.mean())/n.mean())))
    return samples,cases

if __name__=='__main__':
    samples,cases=sweep()
    archive('samples',samples)
    archive('results',cases)
