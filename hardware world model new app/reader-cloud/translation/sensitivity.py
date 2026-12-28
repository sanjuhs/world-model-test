"""Extra loading, slew, sizing and convergence checks for mixed rails."""
from concurrent.futures import ThreadPoolExecutor
import itertools
from cells import a,evaluate,CACHE,HERE,save
from channel import one

def pins():
    for pvt in ('tt','ss','ff'):
        for load in (2,4,8):
            for slew in (20,60,120):
                yield 'up','stack',pvt,load,slew,2
        for load in (7.2,10,15,25):
            for slew in (15,45,100):
                yield 'down','boost',pvt,load,slew,2
    # SS power versus 10–90% slew screen.
    for m,p,n,k in itertools.product([2,3,4],[6,8,10],[1,2],[0,3,5,8]):
        yield 'down',f'{m}_{p}_{n}_{k}','ss',10,45,2

def check():
    for tag in ('tt','ss'):
        for v in ('4_8_2_8','3_10_2_8','boost'):
            yield tag,v,'random',2,10,2
        for load in (7.2,15,25):
            yield tag,'boost','random',2,load,3

if __name__=='__main__':
    a.base.fetch(CACHE)
    with ThreadPoolExecutor(3) as pool:
        save(HERE/'sizing.csv',list(pool.map(evaluate,pins())))
        save(HERE/'loads.csv',list(pool.map(one,check())))
