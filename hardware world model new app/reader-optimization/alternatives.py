"""Sensitivity studies for sustained throughput, component count and input buffering."""
from dataclasses import replace
import numpy as np
from speed import Player, BASE, TRIALS, decode, resident, save


def memory():
    # A 16 Gbit, x32, 32 Gbit/s device has a 128 GB/s theoretical ceiling.
    # Vary the delivered fraction including controller / refresh inefficiency.
    counts = (4, 5, 6, 8, 10, 12)
    fractions = (.60, .75, .85)
    bws = sorted({128*n*f for n in counts for f in fractions})
    out = []
    for s in (Player(),Player(context=8192),Player("W3",weight_bits=3),
              Player("W4_sparse",active_fraction=.5,index_bits_per_weight=.75)):
        for r in resident(s,bws,(1536,2048,2560,3072,4096)):
            for n in counts:
                for f in fractions:
                    if r["effective_memory_GBs"] != 128*n*f:
                        continue
                    out.append(dict(name=s.name, context=s.context, devices=n, data_pins=32*n,
                                    raw_GBs=n*128, delivery=f, effective_GBs=r["effective_memory_GBs"],
                                    peak_GMACs=r["peak_GMACs"], sustained_tps=r["sustained_tps"],
                                    p95_rate=r["p95_rate"]))
    return out


def speculative():
    """Average emitted tokens per verification pass. Conditional acceptance is an input."""
    out = []
    for k in (0,1,2,3,4):
        for r in resident(Player(), (384, 480, 576, 768), tuple(
                c/(k+1) for c in (2048,4096,6144,8192))):
            # Slowing the core by k+1 charges k+1 target positions per verification
            # with one read of each tile. KV is read once, ignoring small added context.
            for draft_ms in (.5, 1.5):
                step = r["mean_ms"] + k*draft_ms
                for a in (.3,.5,.7,.8,.9):
                    expected = sum(a**i for i in range(k+1))
                    out.append(dict(proposals=k, memory_GBs=r["effective_memory_GBs"],
                                    peak_GMACs=round(r["peak_GMACs"]*(k+1)),
                                    conditional_accept=a, draft_ms_each=draft_ms,
                                    target_pass_ms=r["mean_ms"], round_ms=step,
                                    mean_tokens_per_round=expected, mean_tps=1000*expected/step,
                                    target_dense_GMAC_per_token=8*(k+1)/expected))
    return out


def on_demand(s):
    """No full source SRAM pair. Issue directly with a 10 ns startup per tile."""
    rng = np.random.default_rng(55128)
    elapsed = np.zeros((TRIALS,32))
    x = decode.workload(s)
    for count in (40_000_000, 30_000_000, 180_000_000):
        wire = done = prev_done = 0.
        for offset in range(0,count,s.tile_params):
            n = min(s.tile_params,count-offset)
            stall = (rng.random(elapsed.shape) < s.stall_prob)*s.stall_us
            # Source can keep pace after startup. Pad the last slot of each tile.
            frames = np.ceil(n*s.bytes_per_param/512)
            wire = np.maximum(wire,prev_done) + .010 + .010*frames + stall
            prev_done,done = done,np.maximum(done,wire) + n/(1000*s.core)
        elapsed += done + s.barrier_us
    token_ms = elapsed.sum(axis=1)/1000 + 1000*max(x["kv_GB"]/s.kv_GBs,x["attention_GMAC"]/s.core)
    return 1000/token_ms.mean(),1000/np.percentile(token_ms,95)


def throttled():
    rows = []
    for peak in (544,272,136):
        for count in (1,2):
            # Receiver pair limits the compute input. If there's also a TX
            # pair, throttle ROM dispatch to its write capacity.
            s = replace(BASE, core_GMACs=min(BASE.core_GMACs, peak/BASE.bytes_per_param),
                        bank_MHz=BASE.bank_MHz*(peak/BASE.bank if count == 2 else 1))
            if count == 1:
                mean,tail = on_demand(s)
            else:
                r,_ = decode.simulate(s,TRIALS)
                mean,tail = r["sustained_tps"],1000/r["p95_ms"]
            rows.append(dict(buffer_pairs=count, each_direction_GBs=peak,
                             scheduled_ROM_GBs=(s.bank if count == 2 else s.link), core_effective_GMACs=s.core,
                             mean_tps=mean, p95_rate=tail))
    return rows


def stream(trials=20000):
    """Discrete-event queue of frames for streaming without a full tile SRAM.

    Each 10 ns slot can send 4,096 payload bits, enough for 15 or 16 groups of
    64 W4 weights plus scales. Cumulative arrivals honor crossing group boundaries.
    A batch of 128 engines could consume 16 complete groups in a single 4 ns beat.
    Demand one complete frame service per such beat (worst-case group count).
    Simulate a non-overlapping, independently stalled compute interface per frame.
    """
    t = np.random.default_rng(55128)
    n = 425  # one average schedule period's total useful frame count
    offered = np.arange(1,n+1)*4096
    groups = np.diff(np.r_[0, offered//272])
    assert groups.max() == 16 and groups.min() == 15 and offered[-1]%272 == 0
    rows = []
    for hold in (0, 4, 16, 64):
        # While available, the consumer accepts a full frame of groups with
        # 70% probability per 4 ns beat. Inject one additional blackout.
        next_open = peak = 0
        blocked = t.integers(0,n,size=trials)
        for i in range(n):
            release = (i*10+3)//4  # first 250 MHz edge at or after arrival
            start = np.maximum(next_open,release)
            next_open = start + t.geometric(.70,size=trials) + hold*(blocked == i)
            # Arrivals strictly before this completion, including the frame in service.
            arrivals = np.minimum(n, (next_open*4+9)//10)
            peak = np.maximum(peak, arrivals-i)
        rows.append(dict(frames=n, slot_ns=10, blackout_ns=hold*4, trials=trials,
                         ready_probability=.70, p99_peak_frames=int(np.percentile(peak,99,method="higher")),
                         max_frames=int(peak.max()), max_bytes=int(peak.max())*512,
                         traces_over_16_frames=int(np.sum(peak>16)),
                         traces_over_32_frames=int(np.sum(peak>32)),
                         max_drain_ns=int(next_open.max()*4-(n-1)*10)))
    return rows


if __name__ == "__main__":
    save("devices.csv",memory())
    save("speculative.csv",speculative())
    save("throttled.csv",throttled())
    save("fifo.csv",stream())
