"""Compare target KV prefix sharing on the same synthetic decode traces."""
from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from challenge import stress
from system import save

DESIGNS = [(8, 48), (8, 52), (8, 64), (14, 96)]
LENGTH = 512
TRIALS = 4096
SEED = 5443


def capacity(model, start):
    # Three target and two draft positions may be issued even with one token left.
    layers = {8: 32, 14: 48}[model]
    target_bytes = 2 * layers * 1024 * 2
    draft_bytes = 2 * 8 * 256 * 2
    positions = start + LENGTH
    return dict(target_bytes_per_position=target_bytes,
                target_committed_MiB=positions * target_bytes / 2**20,
                target_peak_bytes=(positions + 2) * target_bytes,
                draft_peak_bytes=(positions + 1) * draft_bytes)


def sweep():
    for (model, g), start, reads, bw, price, sync in product(
            DESIGNS, [2048, 8192], [1, 2, 3], [128, 256], [.5, 2.], ['omitted', 'serial']):
        t, e, count = stress(model=model, g=g, start=start, length=LENGTH,
                             p=.85, p2=.85, burst=True, folds=4, util=.7,
                             trials=TRIALS, seed=SEED, return_trials=True,
                             kv_reads=reads, kv_GBs=bw, kv_pJ=price, draft_sync=sync)
        power = e / t
        yield dict(model_B=model, groups=g, start=start, outputs=LENGTH,
                   trials=TRIALS, seed=SEED, draft_sync=sync, prefix_reads=reads, target_GBs=bw,
                   target_pJ_bit=price, **capacity(model, start),
                   mean_passes=count.mean(), mean_ms=t.mean(),
                   aggregate_tps=1000 * LENGTH / t.mean(),
                   input_W=e.sum() / t.sum(), mJ_per_output=e.mean() / LENGTH,
                   **{f'joint_{rate}': int(((t <= LENGTH * 1000 / rate) &
                                              (power < 1)).sum())
                      for rate in [100, 125, 150]})


if __name__ == '__main__':
    save(HERE / 'cache.csv', list(sweep()))
