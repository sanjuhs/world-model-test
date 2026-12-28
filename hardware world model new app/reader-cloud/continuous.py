"""Full-reply rate and input power without adding unused time to passing trials."""
from itertools import product
from challenge import stress
from system import save

def cases():
    for m in [8,14]:
        groups=[32,36,40,43,48,52,56,60,64] if m==8 else [64,96]
        for g,p,burst in product(groups,[.70,.85,.95],[False,True]):
            for folds,util in [(1,1.),(4,1.),(4,.7)]:
                # Reuse the seed so each rate threshold sees the same responses.
                r=stress(model=m,g=g,p=p,burst=burst,limit=150,folds=folds,util=util,continuous=True)
                yield r
                for t in [100,125]:
                    yield stress(model=m,g=g,p=p,burst=burst,limit=t,folds=folds,util=util,continuous=True)

if __name__=='__main__':
    save('continuous.csv',list(cases()))
