"""Lower power alternative. Drive the level converter from both sense-hold NORs."""
from concurrent.futures import ThreadPoolExecutor
from cells import HERE,a,CACHE,save
from channel import one
import array_replay

def cases():
    for tag,_,pattern,n,load,step in array_replay.cases():
        yield tag,'tap_10_2_8',pattern,n,load,step
    for v in ('6_1_3','8_1_5','8_2_8','10_2_8'):
        for tag in ('tt','ss'):
            yield tag,'tap_'+v,'random',2,10,4
    for tag in ('tt','ss'):
        for load in (7.2,10,15,25):
            yield tag,'tap_10_2_8','random',2,load,2

if __name__=='__main__':
    a.base.fetch(CACHE)
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(one,cases()))
    save(HERE/'tap.csv',rows)
