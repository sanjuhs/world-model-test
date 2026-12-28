"""Calibrate selected adapter in the full 32-wire netlist."""
from channel import one
from cells import HERE,a,CACHE,save
from concurrent.futures import ThreadPoolExecutor

def cases():
    for pattern in ('random','quantized'):
        for tag in ('tt','ss'):
            yield tag,'boost',pattern,32,10,6
    yield 'tt','boost','idle',32,10,6

if __name__=='__main__':
    a.base.fetch(CACHE)
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(one,cases()))
    save(HERE/'array.csv',rows)
