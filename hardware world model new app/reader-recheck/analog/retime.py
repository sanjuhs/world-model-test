"""Check the parallel-port TT delay extrema with and without a select phase offset."""
from concurrent.futures import ThreadPoolExecutor
import launch
import link


def sweep():
    for physical in (257, 410):
        for delay in (0, 207):
            for phase in (250, 300):
                yield link.Case(series='direct' if not delay else 'retimed',
                                mux=True, cq_ps=physical-delay, skew_ps=-phase)


if __name__ == '__main__':
    link.base.fetch(link.CACHE)
    with ThreadPoolExecutor(4) as pool:
        link.save('retime.csv', list(pool.map(launch.run, sweep())))
