"""Characterize the revised system, including off-grid loads and service sensitivity."""
from system import save,forecast

def sweep():
    for m in (8,14):
        for t in (1,5,9,10,100,150):
            for fit in ([False,True] if t<=10 else [True]):
                for pattern in ('quantized','random'):
                    for ctx in (2048,8192):
                        for cost in (1,2,4,8):
                            # If the bandwidth cap is insufficient, retain a
                            # failed fixed-width row at the requested rate.
                            try:
                                yield forecast(m,t,pattern,fit=fit,context=ctx,folds=cost)
                            except ValueError as e:
                                if 'infeasible within' not in str(e): raise
                                r=forecast(m,t,pattern,fit=False,context=ctx,folds=cost,max_groups=512)
                                assert not r['rate_ok']
                                yield r

if __name__=='__main__':
    save('retimed.csv',list(sweep()))
