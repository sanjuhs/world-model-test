"""Batch-one speed search. Distinguish streaming from a model already in the player."""
from dataclasses import asdict, dataclass, replace
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
import decode

DEST = HERE / "data"
TRIALS = 64
SEED = 55128
TARGETS = (10, 100, 150, 200, 250)
GBS = (384, 448, 480, 512, 576, 640, 704, 736, 768, 832, 896, 960, 1024, 1152, 1280, 1536)
GMACS = (1024, 1536, 2048, 2560, 3072, 4096)
BASE = decode.Setup()
LOAD_GB = 4.25


def save(name, rows):
    DEST.mkdir(exist_ok=True)
    with (DEST / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                        for k, v in row.items()})


def required():
    rows = []
    for depth in (2048, 8192, 32768):
        x = decode.workload(replace(BASE, context=depth))
        for tps in TARGETS:
            wt = x["weights_GB"] * tps
            rows.append(dict(context=depth, target_tps=tps, weights_GBs=wt,
                             fp16_KV_GBs=x["kv_GB"] * tps,
                             dense_GMACs=8*tps, attention_GMACs=x["attention_GMAC"]*tps,
                             raw_Gbps_per_512_lane=wt*8/.80/512, lanes_at_1G=int(np.ceil(wt*10)),
                             max_mJ_per_token=1000/tps, all_W_to_weight_pJ_bit=1000/(8*wt),
                             all_W_to_dense_pJ_MAC=1000/(8*tps)))
    return rows


def direct():
    """Retain all three pipelined stages and the earlier token simulator."""
    rows = []
    for profile, base in (
        ("original", BASE),
        ("accelerated", replace(BASE, bank_MHz=125, receiver_GBs=1200,
                                core_GMACs=3072, kv_GBs=384, stall_prob=.02, stall_us=1)),
    ):
        for rate in (1, 2, 8, 10, 12.451171875, 14, 16, 20, 24):
            s = replace(base, raw_Gbps=rate)
            r, _ = decode.simulate(s, TRIALS)
            rows.append(dict(profile=profile, **asdict(s), **r, p95_rate=1000/r["p95_ms"]))
    return rows


@dataclass(frozen=True)
class Player:
    # One shared memory pool. Dense reads and attention are serialized by layer.
    name: str = "W4"
    context: int = 2048
    weight_bits: float = 4
    active_fraction: float = 1.
    index_bits_per_weight: float = 0
    kv_bits: int = 16
    stall_probability: float = .02
    stall_us: float = 1.
    barrier_us: float = 2.
    tile: int = 2**20
    compute_efficiency: float = .70
    attention_fraction: float = 1.  # effective attention versus dense MAC throughput

    @property
    def bytes_per_weight(self):
        return (self.weight_bits*self.active_fraction + 16/64 + self.index_bits_per_weight)/8

    @property
    def attention(self):
        return decode.workload(replace(BASE, context=self.context))


def resident(s, bandwidths=GBS, cores=GMACS, trials=TRIALS):
    """Time in microseconds, two buffers, independent stall replicates.

    All bandwidths are effective decimal GB/s BEFORE the modeled interruptions.
    A buffer cannot be overwritten until its current compute job finishes.
    Memory fetches of the next tile can overlap the current tile's MACs.
    """
    rng = np.random.default_rng(SEED)
    bw = np.asarray(bandwidths, dtype=float)[None, None, :, None]
    rate = np.asarray(cores, dtype=float)[None, None, None, :] * s.compute_efficiency
    stages = (40_000_000, 30_000_000, 180_000_000)
    assert sum(stages) * 32 == 8_000_000_000
    dense_us = 0.
    tiles = 0
    for count in stages:
        ready = done = prev_done = 0.
        for offset in range(0, count, s.tile):
            n = min(s.tile, count - offset)
            stall = (rng.random((trials, 32, 1, 1)) < s.stall_probability) * s.stall_us
            ready = np.maximum(ready, prev_done) + n*s.bytes_per_weight/(1000*bw) + stall
            prev_done, done = done, np.maximum(ready, done) + n*s.active_fraction/(1000*rate)
            tiles += 32
        dense_us += done.sum(axis=1) + 32*s.barrier_us
    work = s.attention
    kv_gb = work["kv_GB"] * s.kv_bits/16
    kv_ms = 1000*kv_gb / bw[0]
    attn_ms = 1000*work["attention_GMAC"] / (rate[0]*s.attention_fraction)
    elapsed = dense_us/1000 + np.maximum(kv_ms, attn_ms)
    means = elapsed.mean(axis=0)
    p95 = np.percentile(elapsed, 95, axis=0)
    out = []
    for i, memory in enumerate(bandwidths):
        for j, core in enumerate(cores):
            out.append(dict(**asdict(s), effective_memory_GBs=memory, peak_GMACs=core,
                            effective_GMACs=core*s.compute_efficiency, tiles=tiles,
                            weight_GB=8*s.bytes_per_weight, KV_GB=kv_gb, attn_GMAC=work["attention_GMAC"],
                            double_buffer_bytes=int(2*s.tile*s.bytes_per_weight),
                            mean_dense_ms=dense_us[:, i, j].mean()/1000,
                            KV_ms=kv_ms[0, i, 0], attention_ms=attn_ms[0, 0, j],
                            mean_ms=means[i,j], p95_ms=p95[i,j],
                            sustained_tps=1000/means[i,j], p95_rate=1000/p95[i,j]))
    return out


def candidates():
    yield Player()
    yield Player("W4_old_stalls", stall_probability=.10, stall_us=4)
    yield Player("W4_half_attention", attention_fraction=.5)
    yield Player("W4_doubled_barrier", barrier_us=4)
    yield Player("W4_small_tiles", tile=2**18)
    yield Player("W4_kv8", kv_bits=8)
    yield Player("W3", weight_bits=3)
    yield Player("W2", weight_bits=2)
    # Exactly two nonzero nibbles per four weights. Store a three-bit index
    # per quartet and keep the full count of scale factors.
    yield Player("W4_sparse", active_fraction=.5, index_bits_per_weight=.75)


def frontier(rows):
    """Keep every (memory, compute) pair with no cheaper feasible pair in both axes."""
    choices = []
    for name, depth in sorted({(r["name"],r["context"]) for r in rows}):
        subset = [r for r in rows if r["name"] == name and r["context"] == depth]
        for target in TARGETS[1:]:
            reached = [r for r in subset if r["p95_rate"] >= target]
            best = float("inf")
            for r in sorted(reached, key=lambda x: (x["effective_memory_GBs"], x["peak_GMACs"])):
                if r["peak_GMACs"] >= best:
                    continue
                best = r["peak_GMACs"]
                choices.append(dict(target_tps=target, **r))
    return choices


def main():
    save("requirements.csv", required())
    save("direct.csv", direct())
    rows = []
    for s in candidates():
        for d in ((2048,8192,32768) if s.name in ("W4","W4_kv8") else (2048,)):
            rows.extend(resident(replace(s, context=d)))
    save("resident.csv",rows)
    best = frontier(rows)
    save("frontier.csv",best)
    for r in best:
        if r["name"] in ("W4","W3","W4_sparse"):
            print(r["name"],r["context"],r["target_tps"],r["effective_memory_GBs"],r["peak_GMACs"],
                  round(r["sustained_tps"],2),round(r["p95_rate"],2))


if __name__ == "__main__":
    main()
