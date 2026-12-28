"""RX handoff referenced to next rising full-rail input clock edge."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

import link


def capture(c, bits, w, phase_ps=0):
    ui = 1000 / c.gbps
    t = w[:, 0] * 1e12
    rises = link.base.rising(t, w[:, 18]/link.CORE)
    nominal = link.PRE + (link.WARM + 2.5 + np.arange(0, len(bits), 2))*ui + phase_ps
    idx = np.searchsorted(rises, nominal - .5*ui)
    if not np.all(np.searchsorted(rises, nominal + .5*ui) - idx == 1):
        raise ValueError('missing or extra RX clock crossing')
    offsets = np.arange(-int(ui), int(ui)+1)
    tcheck = rises[idx, None] + offsets[None, :]
    signed = 2*bits.reshape(-1, 4).astype(float) - 1
    q = np.stack([np.interp(tcheck, t, v) for v in w[:, 10:14].T], axis=-1)
    delta = (q - link.CORE/2)*signed[:, None, :]
    good = np.all(delta >= .30, axis=(0, 2))
    bad = offsets[~good]
    failed = int((delta[:, int(ui)] <= 0).sum())
    pre, post = None, None
    if good[int(ui)]:
        pre = -bad[bad < 0].max() - 1 if (bad < 0).any() else int(ui)
        post = bad[bad > 0].min() - 1 if (bad > 0).any() else int(ui)
    return dict(pair_errors=failed, before_rise_ps=pre, after_rise_ps=post)


def row(c, b, w, log):
    return dict(series=c.series, traffic=c.traffic, gbps=c.gbps, pF=c.pF, vio=c.vio,
                skew_ps=c.skew_ps, checked=b.size, **capture(c, b, w))


def run(c):
    return row(c, *link.simulate(c))


if __name__ == '__main__':
    link.base.fetch(link.CACHE)
    with ThreadPoolExecutor(4) as pool:
        link.save('capture.csv', list(pool.map(run, link.cases())))
