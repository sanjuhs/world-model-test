"""Dimensional checks, accounting invariants and independent checks of published thresholds."""
from dataclasses import replace
import csv
import math
import unittest

import numpy as np

from decode import (ARCHS, DATA, MODELS, TARGETS, Energy, Setup, anchor_rows,
                    power, simulate, workload)


def read(filename):
    with (DATA / filename).open() as f:
        return list(csv.DictReader(f))


class DecodeChecks(unittest.TestCase):
    def test_first_order_bound(self):
        rows = list(anchor_rows())
        np.testing.assert_allclose([r["total_W"] for r in rows], [.66, .82, 1.14, 2.1])
        self.assertEqual(rows[0]["lane_Mbps"], 625)
        self.assertEqual(rows[0]["extra_limit_pJ_bit"], 1.5625)
        self.assertEqual(rows[0]["slice_mW"], 7.8125)
        bare = Setup(metadata=0, bank_eff=1)
        self.assertEqual(bare.bank, 1024)
        self.assertEqual(bare.link, 51.2)
        self.assertEqual(bare.link / workload(bare)["payload_GB"], 12.8)
        self.assertEqual(replace(bare, bank_MHz=500).bank, 8192)

    def test_model_flow(self):
        self.assertAlmostEqual(workload(Setup())["weights_GB"], 4.25)
        w = workload(Setup(arch="near"))
        self.assertAlmostEqual(w["payload_GB"] * 1e9, 1703936)
        self.assertAlmostEqual(w["kv_GB"] * 1e9, 268566528, places=5)
        for model in MODELS:
            for arch in ARCHS:
                s = Setup(model, arch)
                r, samples = simulate(s)
                self.assertTrue(np.all(samples >= r["core_ms"] + r["kv_ms"] - 1e-8))
                self.assertLess(r["sustained_tps"], r["ideal_dense_tps"])
                self.assertLess(r["sustained_payload_GBs"], s.link)
                self.assertLess(r["sustained_weights_GBs"], s.bank)

    def test_component_accounting(self):
        s = Setup()
        r, _ = simulate(s)
        # SI units, with idle costs paid once and no common power anchor.
        common = (34e9 * .30e-12 + (8e9 + 536870912) * 2e-12
                  + 268566528 * 8 * 4e-12 + .003)
        for delta in [0, .5, 1, 2, 5]:
            e = Energy(link_pJ_bit=delta)
            for target in TARGETS:
                c = power(s, r, target, e)
                f = min(target, r["sustained_tps"])
                expected = .1 + f * (common + 34e9 * delta * 1e-12)
                self.assertAlmostEqual(c["total_W"], expected)
                self.assertAlmostEqual(c["J_token"] * f, expected)
                self.assertAlmostEqual(c["saturated_J_token"] * r["sustained_tps"],
                                       c["saturated_W"])
                self.assertLessEqual(c["link_average_increment_W"], c["link_peak_increment_W"])
        self.assertAlmostEqual(power(s, r, 10)["total_W"], .8286787072)
        self.assertEqual(power(s, r, 20)["meets_both"], 0)

    def test_budget_crossing(self):
        for arch in ARCHS:
            s = Setup(arch=arch)
            r, _ = simulate(s)
            limit = power(s, r, 10)["link_limit_pJ_bit_at_target"]
            self.assertAlmostEqual(power(s, r, 10, Energy(link_pJ_bit=limit))["total_W"], 1)
            for factor, success in [(.999, 1), (1.001, 0)]:
                c = power(s, r, 10, Energy(link_pJ_bit=limit * factor))
                self.assertEqual(c["meets_both"], success)

    def test_nominal_latency_and_traces(self):
        target = read("targets.csv")
        self.assertEqual(len(target), 18)
        for row in target:
            s = Setup(int(row["model_B"]), row["arch"])
            r, times = simulate(s)
            traces = [float(x["latency_ms"]) for x in read("traces.csv")
                      if x["model_B"] == row["model_B"] and x["arch"] == s.arch]
            np.testing.assert_allclose(times, traces, rtol=1e-10)
            c = power(s, r, int(row["target_tps"]))
            for k in ["achieved_tps", "total_W", "J_token", "meets_rate", "meets_both"]:
                self.assertAlmostEqual(float(row[k]), c[k], places=8)

    def test_cutoffs(self):
        for row in read("cutoffs.csv"):
            s = Setup(int(row["model_B"]), row["arch"])
            target = int(row["target_tps"])
            raw = row["min_raw_Gbps_per_wire"]
            if raw:
                for scale in (.9999, 1.0001):
                    r, _ = simulate(replace(s, raw_Gbps=float(raw) * scale))
                    self.assertEqual(r["sustained_tps"] >= target, scale > 1)
            else:
                self.assertLess(simulate(replace(s, raw_Gbps=4))[0]["sustained_tps"], target)
            if row["max_context_at_1Gbps"]:
                n = int(row["max_context_at_1Gbps"])
                self.assertGreaterEqual(simulate(replace(s, context=n))[0]["sustained_tps"], target)
                self.assertLess(simulate(replace(s, context=n+1))[0]["sustained_tps"], target)

    def test_joint_budget(self):
        rows = read("combined.csv")
        pairs = {(r["case"], r["traffic"], r["raw_Gbps"]): r for r in read("slice_pairs.csv")}
        for r in rows:
            p = pairs[r["case"], r["traffic"], r["raw_Gbps"]]
            self.assertTrue(all(int(p[x + "_guard_pass"]) for x in "ABC"))
            signal = float(p["C_minus_A_pJ_bit"])
            endpoints = float(r["endpoint_pJ_bit"])
            rate = float(r["achieved_tps"])
            expected = .1 + rate * (.03886787072 + .034 * (signal + endpoints))
            self.assertAlmostEqual(expected, float(r["achieved_W"]), places=9)
            self.assertAlmostEqual(float(r["target_slice_Gbps"]), 5.3125)
        random = next(r for r in read("joint_limits.csv")
                      if r["traffic"] == "random" and float(r["endpoint_pJ_bit"]) == .5)
        self.assertEqual(random["binding"], "power")
        self.assertAlmostEqual(float(random["joint_ground_limit_pF"]), 2.33414, places=4)

    def test_ber_trial_count(self):
        n = 3_000_000_000_000
        self.assertLess(-math.expm1(math.log(.05) / n), 1e-12)
        self.assertEqual(n / 1e9 / 60, 50)


if __name__ == "__main__":
    unittest.main()
