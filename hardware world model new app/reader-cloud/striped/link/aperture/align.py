"""Intersect analog capture intervals with actual receiver timing screens."""
from probe import D,rows,save,EARLY,LATE,CORNERS,SLEW

def sources():
    # Use the original digital reference for each trace, including failures.
    for r in rows(D.parent/'channel.csv'):
        yield ('hot' if r['corner']=='ss' else 'common',540 if r['corner']=='ss' else 400,r)
    for pattern in ('random','quantized'):
        yield 'common',400,rows(D.parent/'fast'/(pattern+'_475.csv'))[0]

def grid():
    data=rows(D/'sta.csv')
    traces=list(sources())
    for early in EARLY:
        for late in LATE:
            x=[r for r in data if int(r['earliest_ps'])==early and int(r['latest_ps'])==late]
            assert len(x)==len(CORNERS)*len(SLEW)
            margins={k:min(float(r[k]) for r in x) for k in
                      ('setup_ps','hold_ps','input_setup_ps','input_hold_ps')}
            valid=all(int(r['passed']) for r in x)
            for label in ('common','hot'):
                windows=[]
                for tag,ref,r in traces:
                    if label!=tag: continue
                    assert int(r['pass_screen']) and not int(r['transition_errors'])
                    assert 5<=float(r['slew_min_ps'])<=float(r['slew_max_ps'])<=100
                    # With capture delay c, prior digital edge shifts by c-ref.
                    # Therefore arrival(c) = arrival(ref) + ref - c.
                    windows.append((ref+max(-float(r['setup_ps']),float(r['last_ps'])-late),
                                    ref+min(float(r['hold_ps']),float(r['first_ps'])-early)))
                low=max(a for a,b in windows)
                high=min(b for a,b in windows)
                sample=475 if label=='common' else 665
                midpoint=round((low+high)*.5)
                radius=min(midpoint-low,high-midpoint)
                yield dict(early_ps=early,late_ps=late,**margins,sta_ok=int(valid),traces=label,
                           sample_ps=sample,low_ps=low,high_ps=high,center_ps=midpoint,
                           residual_ps=radius,passed=int(valid and radius>=0))

if __name__=='__main__':save(D/'align.csv',list(grid()))
