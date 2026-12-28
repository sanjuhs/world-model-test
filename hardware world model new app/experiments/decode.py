"""Batch-one synthetic decode. All rates are decimal. No fitted device constants."""
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
import csv

import numpy as np

MODELS = {1: (16, 2048, 512), 3: (24, 3072, 512), 8: (32, 4096, 1024)}
ARCHS = ("storage", "near")
TARGETS = (5, 10, 20)
TRIALS = 32
SEED = 42017
DATA = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Setup:
    model_B: int = 8
    arch: str = "storage"
    context: int = 2048
    metadata: float = 1 / 16  # extra bytes relative to packed weights
    raw_Gbps: float = 1.0    # per lane
    framing: float = 0.80
    lanes: int = 512
    receiver_GBs: float = 100
    bank_MHz: float = 62.5
    bank_eff: float = 0.65
    core_GMACs: float = 256
    core_eff: float = 0.70
    kv_GBs: float = 32
    tile_params: int = 2**20
    buffers: int = 2
    stall_prob: float = 0.10
    stall_us: float = 4
    barrier_us: float = 2

    @property
    def link(self):
        return self.lanes * self.raw_Gbps * self.framing / 8  # GB/s

    @property
    def bank(self):
        return 512 * 32 * self.bank_MHz * 1e-3 * self.bank_eff  # GB/s

    @property
    def core(self):
        return self.core_GMACs * self.core_eff

    @property
    def bytes_per_param(self):
        return 0.5 * (1 + self.metadata)


@dataclass(frozen=True)
class Energy:
    # All are scenario inputs, never readings. Link includes both ends net of A.
    common_W: float = 0.080
    link_bias_W: float = 0.020
    rom_pJ_bit: float = 0.30
    mac_pJ: float = 2.0
    kv_pJ_bit: float = 4.0
    misc_mJ_B: float = 0.375
    link_pJ_bit: float = 1.0
    near_mac_factor: float = 1.0


def workload(s):
    if s.arch not in ARCHS:
        raise ValueError(s.arch)
    layers, width, kv_width = MODELS[s.model_B]
    # Batch one. Round trips for QKV, output projection and a fused MLP.
    weight = s.model_B * s.bytes_per_param  # GB per token
    vectors = layers * (6 * width + 2 * kv_width) * 2e-9
    return dict(weights_GB=weight, payload_GB=weight if s.arch == "storage" else vectors,
                kv_GB=4e-9 * layers * kv_width * (s.context + 1),
                attention_GMAC=2e-9 * layers * width * s.context)


def pipeline(s, params, batch, rng):
    """Finish in us for independent instances of one projection group.

    Each buffer stays occupied through the downstream operation. The stages
    can overlap on distinct tiles. Bundled link and receiver stream in lockstep.
    """
    zero = np.zeros(batch)
    rom = wire = core = stalls = zero
    wire_slots = [zero] * s.buffers
    compute_slots = [zero] * s.buffers
    starts = range(0, params, s.tile_params)
    for i, offset in enumerate(starts):
        k = i % s.buffers
        count = min(s.tile_params, params - offset)
        size = count * s.bytes_per_param / 1000  # decimal kB, kB/(GB/s) = us
        if s.arch == "storage":
            rom = np.maximum(rom, wire_slots[k]) + size / s.bank
            jitter = (rng.random(batch) < s.stall_prob) * s.stall_us
            stalls = stalls + jitter
            wire = np.maximum(np.maximum(wire, rom), compute_slots[k])
            wire = wire + size / min(s.link, s.receiver_GBs) + jitter
            wire_slots[k] = wire
            ready = wire
        else:
            rom = np.maximum(rom, compute_slots[k]) + size / s.bank
            ready = rom
        core = np.maximum(core, ready) + count / (1000 * s.core)
        compute_slots[k] = core
    if s.arch == "near":
        # One vector send and one return, serial with this group's compute.
        stalls = rng.binomial(2, s.stall_prob, batch) * s.stall_us
        core = core + stalls
    return core, stalls, len(starts)


def simulate(s, trials=TRIALS):
    """Replicate a fixed-context token across independent stall traces."""
    rng = np.random.default_rng(SEED + s.model_B)
    w = workload(s)
    layers = MODELS[s.model_B][0]
    block = s.model_B * 10**9 // layers
    groups = (block * 16 // 100, block * 12 // 100, block * 72 // 100)
    assert sum(groups) * layers == s.model_B * 10**9
    elapsed = np.zeros((trials, layers))
    stalled = np.zeros_like(elapsed)
    tiles = 0
    for group in groups:
        times, stalls, count = pipeline(s, group, elapsed.shape, rng)
        elapsed += times + s.barrier_us
        stalled += stalls
        tiles += count * layers
    link_ms = 1000 * w["payload_GB"] / s.link
    rx_ms = 1000 * w["payload_GB"] / s.receiver_GBs
    bank_ms = 1000 * w["weights_GB"] / s.bank
    core_ms = 1000 * s.model_B / s.core
    kv_ms = 1000 * w["kv_GB"] / s.kv_GBs
    attn_ms = 1000 * w["attention_GMAC"] / s.core
    # Attention follows QKV in each layer and blocks the output projection.
    # Adding its total here is equivalent since each group drains at its barrier.
    token_ms = elapsed.sum(axis=1) / 1000 + max(kv_ms, attn_ms)
    if s.arch == "near":
        token_ms += max(link_ms, rx_ms)
    demands = dict(bank=bank_ms, core=core_ms, link=link_ms, receiver=rx_ms)
    ideal = max(demands.values()) if s.arch == "storage" else (
        max(bank_ms, core_ms) + max(link_ms, rx_ms))
    rate = 1000 / token_ms.mean()
    return dict(**w, tiles=tiles, link_peak_GBs=s.link, bank_effective_GBs=s.bank,
                core_effective_GMACs=s.core, bank_ms=bank_ms, link_ms=link_ms,
                rx_ms=rx_ms, core_ms=core_ms, kv_ms=kv_ms, attention_compute_ms=attn_ms,
                barrier_ms=layers * len(groups) * s.barrier_us / 1000,
                injected_stall_ms=stalled.sum(axis=1).mean() / 1000,
                largest_dense_demand=max(demands, key=demands.get),
                ideal_dense_tps=1000 / ideal, mean_ms=token_ms.mean(),
                p95_ms=np.percentile(token_ms, 95), sustained_tps=rate,
                sustained_payload_GBs=w["payload_GB"] * rate,
                sustained_weights_GBs=w["weights_GB"] * rate), token_ms


def power(s, result, target, e=Energy()):
    """Time-average watts at delivered throughput. pJ × G = mJ."""
    capacity = result["sustained_tps"]
    rate = min(capacity, target)
    link_bits = result["payload_GB"] * 8
    costs = dict(rom_mJ=result["weights_GB"] * 8 * e.rom_pJ_bit,
                 dense_mJ=s.model_B * e.mac_pJ * (e.near_mac_factor if s.arch == "near" else 1),
                 attn_mJ=result["attention_GMAC"] * e.mac_pJ,
                 kv_mJ=result["kv_GB"] * 8 * e.kv_pJ_bit,
                 misc_mJ=s.model_B * e.misc_mJ_B)
    base = sum(costs.values())
    link = link_bits * e.link_pJ_bit
    bias = e.common_W + e.link_bias_W
    dynamic_J = (base + link) / 1000
    # Negative headroom means even a free data path misses the budget.
    max_link = ((1 - bias) * 1000 / target - base) / link_bits
    watts = bias + dynamic_J * rate
    return dict(**costs, link_mJ=link, bias_W=bias, dynamic_J_token=dynamic_J,
                target_tps=target, target_GBs=target * result["payload_GB"],
                achieved_tps=rate, achieved_GBs=rate * result["payload_GB"],
                total_W=watts, J_token=watts / rate, meets_rate=int(rate >= target),
                meets_both=int(watts < 1 and rate >= target),
                link_limit_pJ_bit_at_target=max_link,
                one_W_tps_ceiling=min(capacity, (1 - bias) / dynamic_J),
                saturated_W=bias + capacity * dynamic_J,
                saturated_J_token=dynamic_J + bias / capacity,
                link_peak_increment_W=e.link_bias_W + min(s.link, s.receiver_GBs)
                                      * 8 * e.link_pJ_bit / 1000,
                link_average_increment_W=e.link_bias_W + rate * link / 1000)


def save(filename, rows):
    DATA.mkdir(exist_ok=True)
    with (DATA / filename).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})


def anchor_rows():
    """Reproduce the proposal separately from the component study."""
    bits = 8e9 * 4
    baseline_W, tps = 0.5, 10
    for delta in (0.5, 1.0, 2.0, 5.0):
        total = baseline_W + bits * tps * delta * 1e-12
        yield dict(extra_pJ_useful_bit=delta, base_W=baseline_W, total_W=total,
                   J_token=total / tps, extra_limit_pJ_bit=(1 - baseline_W) / (bits * tps) * 1e12,
                   payload_GBs=bits * tps / 8e9, lane_Mbps=bits * tps / 512e6,
                   slice_mW=(1 - baseline_W) * 1000 / 64)


def scenarios():
    """Vary only the stated field(s) relative to the default 8B model."""
    for arch in ARCHS:
        base = Setup(arch=arch)
        yield 'reference', base
        for field, values in {
            "metadata": [0, 1/32, 1/8, 1/4],
            "context": [128, 512, 4096, 8192, 16384],
            "bank_MHz": [2, 4, 8, 100],
            "receiver_GBs": [25, 40, 50, 200],
            "core_GMACs": [96, 128, 192, 384, 512],
            "kv_GBs": [8, 16, 64],
            "stall_prob": [0, 0.25, 0.50],
            "framing": [0.64, 0.9, 1],
            "buffers": [1, 3],
            "tile_params": [2**17, 2**19, 2**22, 2**24],
        }.items():
            for value in values:
                yield f"{field}={value}", replace(base, **{field: value})
        # Explore rate limits under a deliberately faster receiver/core/memory design.
        yield "fast_path", replace(base, raw_Gbps=2.5, core_GMACs=384,
                                   receiver_GBs=150, kv_GBs=64)
        yield "short_context_fast_core", replace(base, context=512, core_GMACs=384)


def build():
    measurements, trials, sweep, energy_grid, variants, speeds = [], [], [], [], [], []
    for model, arch in product(MODELS, ARCHS):
        s = Setup(model_B=model, arch=arch)
        result, latencies = simulate(s)
        for i, ms in enumerate(latencies):
            trials.append(dict(model_B=model, arch=arch, trial=i, latency_ms=ms))
        for target in TARGETS:
            costs = power(s, result, target)
            measurements.append(dict(**asdict(s), **asdict(Energy()), **result, **costs))
            for delta in [0, 0.25, 0.5, 1, 1.5, 2, 5]:
                e = Energy(link_pJ_bit=delta)
                sweep.append(dict(model_B=model, arch=arch, **asdict(e),
                                  **power(s, result, target, e)))
        for raw in [0.25, 0.5, 0.625, 0.75, 0.78125, 0.8, 0.9, 0.95, 1, 1.1,
                    1.25, 1.5, 1.75, 2, 2.5, 3, 4]:
            config = replace(s, raw_Gbps=raw)
            r, _ = simulate(config)
            speeds.append(dict(model_B=model, arch=arch, raw_Gbps=raw, **r,
                               **power(config, r, 10)))
        if model != 8:
            continue
        # A design grid, not a prior distribution or a yield estimate.
        for rom, mac, kv, bias, link, factor in product(
                (0.1, 0.3, 0.7), (1, 2, 4), (1, 4, 10), (0.03, 0.08, 0.18),
                (0.5, 1, 2), (1, 1.5, 2) if arch == 'near' else (1,)):
            e = Energy(common_W=bias, rom_pJ_bit=rom, mac_pJ=mac, kv_pJ_bit=kv,
                       link_pJ_bit=link, near_mac_factor=factor)
            energy_grid.append(dict(arch=arch, **asdict(e), **power(s, result, 10, e)))
    for label, config in scenarios():
        result, _ = simulate(config)
        variants.append(dict(scenario=label, **asdict(config), **result,
                             **power(config, result, 10)))
    save("anchor.csv", list(anchor_rows()))
    save("targets.csv", measurements)
    save("traces.csv", trials)
    save("link_energy.csv", sweep)
    save("cost_grid.csv", energy_grid)
    save("sensitivity.csv", variants)
    save("speeds.csv", speeds)
    for row in measurements:
        if row["target_tps"] == 10:
            print(f'{row["model_B"]}B {row["arch"]:7}  {row["sustained_tps"]:7.3f} tok/s max, '
                  f'{row["total_W"]:.4f} W at {row["achieved_tps"]:g} tok/s')


if __name__ == "__main__":
    build()
