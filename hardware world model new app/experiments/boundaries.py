"""Relate the connector simulation to the system model and solve rate cutoffs."""
from csv import DictReader
from dataclasses import replace
from itertools import product

from scipy.optimize import brentq

import slice as coupon
from decode import (ARCHS, DATA, MODELS, TARGETS, Energy, Setup, power, save,
                    simulate)


def bisect_bound(s, field, low, high, target, increasing=True):
    """Find the throughput crossing under fixed stall draws, not an electrical limit."""
    def passes(value):
        result, _ = simulate(replace(s, **{field: value}))
        return result["sustained_tps"] >= target
    if passes(low) == passes(high):
        return None
    for _ in range(34):
        mid = (low + high) / 2
        if passes(mid) == increasing:
            high = mid
        else:
            low = mid
    return high if increasing else low


def cutoffs():
    for model, arch, target in product(MODELS, ARCHS, TARGETS):
        s = Setup(model, arch)
        result, _ = simulate(s)
        link = bisect_bound(s, "raw_Gbps", 0.000001, 4, target)
        context = bisect_bound(s, "context", 0, 131072, target, increasing=False)
        e = power(s, result, target)
        yield dict(model_B=model, arch=arch, target_tps=target,
                   min_raw_Gbps_per_wire=link, max_context_at_1Gbps=(
                       int(context) if context is not None else None),
                   power_bound_pJ_bit=e["link_limit_pJ_bit_at_target"],
                   meets_rate=e["meets_rate"], meets_both=e["meets_both"])


def join_cases():
    """Do not add channel work on top of the aggregate link estimate."""
    nominal = Setup()
    target = 10
    with (DATA / "slice_pairs.csv").open() as source:
        pairs = list(DictReader(source))
    by_speed = {}
    for p in pairs:
        raw = float(p["raw_Gbps"])
        if raw not in by_speed:
            config = replace(nominal, raw_Gbps=raw)
            by_speed[raw] = config, simulate(config)[0]
        s, result = by_speed[raw]
        # Require both center replay and conservative timing for all three paths.
        timing = all(int(p[x + "_guard_pass"]) for x in "ABC")
        if not timing or not p["C_minus_A_pJ_bit"] or not p["C_minus_B_pJ_bit"]:
            continue
        physical = float(p["C_minus_A_pJ_bit"])
        contact = float(p["C_minus_B_pJ_bit"])
        bits = result["payload_GB"] * 8 * target  # Gbit/s, metadata included
        for extra in (0, 0.25, 0.5, 0.75, 1, 2):
            net = physical + extra
            costs = power(s, result, target, Energy(link_pJ_bit=net))
            ceiling = costs["link_limit_pJ_bit_at_target"]
            yield dict(case=p["case"], traffic=p["traffic"], raw_Gbps=raw,
                       C_minus_A_pJ_bit=physical, C_minus_B_pJ_bit=contact,
                       endpoint_pJ_bit=extra, link_pJ_bit=net,
                       max_endpoint_pJ_bit_at_target=ceiling - physical,
                       target_slice_Gbps=bits / 64,
                       physical_slice_mW_at_target=physical * bits / 64,
                       joint_slice_mW_at_target=contact * bits / 64,
                       max_endpoint_slice_mW_at_target=(ceiling - physical) * bits / 64,
                       achieved_tps=costs["achieved_tps"], achieved_W=costs["total_W"],
                       J_token=costs["J_token"], meets_rate=costs["meets_rate"],
                       meets_both=costs["meets_both"])


def joint_limits():
    """For the storage-only 8B case, intersect timing, rate and power constraints."""
    config = Setup()
    result, _ = simulate(config)
    target = 10
    cap = power(config, result, target)["link_limit_pJ_bit_at_target"]
    assert config.raw_Gbps == 1 and result["sustained_tps"] >= target
    with (DATA / "slice_limits.csv").open() as f:
        timing_limit = float(next(row["joint_ground_pF_at_guard_zero"]
                                  for row in DictReader(f) if row["raw_Gbps"] == "1"))
    for name, bits, framed in coupon.traffic():
        local = coupon.fixtures()["A"]
        a = coupon.replay(bits, bits.size, local,
                          coupon.channel_response(local, config.framing))["pJ_verified_bit"]

        def physical(added):
            ch = coupon.fixtures(contact_c=added)["C"]
            response = coupon.channel_response(ch, config.raw_Gbps)
            return coupon.replay(framed, bits.size, ch, response)["pJ_verified_bit"] - a

        floor, upper = physical(0), physical(timing_limit)
        for endpoint in (0, 0.25, 0.5, 0.75, 1, 1.25):
            budget = cap - endpoint
            if budget <= floor:
                limit, binding = None, "over_budget_at_zero_added_ground_C"
            elif budget >= upper:
                limit, binding = timing_limit, "timing"
            else:
                limit = brentq(lambda load: physical(load) - budget, 0, timing_limit)
                binding = "power"
            yield dict(traffic=name, endpoint_pJ_bit=endpoint,
                       signal_budget_pJ_bit=budget, timing_limit_pF=timing_limit,
                       joint_ground_limit_pF=limit, binding=binding)


if __name__ == "__main__":
    save("joint_limits.csv", list(joint_limits()))
    save("combined.csv", list(join_cases()))
    save("cutoffs.csv", list(cutoffs()))
