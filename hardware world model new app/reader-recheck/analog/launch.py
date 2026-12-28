"""Stress the serializer handoff across parallel-input delays and strobe phases."""
from concurrent.futures import ThreadPoolExecutor
import argparse

import capture
import link


def sweep():
    for cq in (50, 150, 250, 350):
        for skew in (-100, -200, -300):
            yield link.Case(series='cq', mux=True, cq_ps=cq, skew_ps=skew)
    for t in ('quantized', 'random'):
        yield link.Case(series='heavy', mux=True, pF=3.2, cq_ps=150, skew_ps=-250, traffic=t)
        yield link.Case(series='fast', mux=True, gbps=3, cq_ps=150, skew_ps=-200, traffic=t)
        yield link.Case(series='loaded', mux=True, cq_ps=150, skew_ps=-200, traffic=t, load_fF=25)


def run(c):
    b, w, log = link.simulate(c)
    r = dict(**link.analyze(c, b, w, log), **capture.capture(c, b, w))
    print(*(r[k] for k in ('series', 'traffic', 'gbps', 'pF', 'skew_ps', 'cq_ps',
                            'errors', 'pad_margin_mV', 'total_fJ',
                            'before_rise_ps', 'after_rise_ps')), flush=True)
    return r


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    link.base.fetch(link.CACHE)
    with ThreadPoolExecutor(args.workers) as pool:
        link.save('launch.csv', list(pool.map(run, sweep())))
