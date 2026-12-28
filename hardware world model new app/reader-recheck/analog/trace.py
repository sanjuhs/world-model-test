"""Archive one complete DDR word per lane (8 UI) at original solver points."""
from pathlib import Path

import numpy as np

import link


def export(w):
    ui = 500
    t = w[:, 0]*1e12 - (link.PRE + link.WARM*ui)
    keep = (t >= 0) & (t < 8 * ui)
    header = 'ps,' + ','.join(r+'_A' for r in link.RAILS)
    header += ',ce_V,co_V,pad0_V,pad1_V,qe0_V,qe1_V,qo0_V,qo1_V'
    table = np.column_stack((t[keep], w[keep, 1:14]))
    np.savetxt(Path(__file__).with_name('first-byte.csv'), table, fmt='%.9g',
               delimiter=',', header=header, comments='')


if __name__ == '__main__':
    link.base.fetch(link.CACHE)
    bits, wave, log = link.simulate(link.Case())
    print(link.analyze(link.Case(), bits, wave, log))
    export(wave)
