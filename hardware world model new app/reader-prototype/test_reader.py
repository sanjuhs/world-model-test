"""Cross-check the published reader reports without the PDK or a waveform archive."""
import math
from pathlib import Path
import re
import unittest

from summarize import combine, read

BASE = Path(__file__).resolve().parent


class Reader(unittest.TestCase):
    def test_reference_rate(self):
        # FP16 scale per 64 four-bit weights. 64 groups of 8 lanes.
        gbps = 8e9 * (4 + 16 / 64) * 10 / 1e9
        self.assertEqual(gbps / 8, 42.5)
        self.assertEqual(gbps / 64, 5.3125)
        self.assertEqual(gbps / 64 / (8 * .8), 425 / 512)
        self.assertEqual(500 / 64, 7.8125)

    def test_reports(self):
        rows = read("combined.csv")
        self.assertEqual(len(rows), 16)
        for actual, expected in zip(rows, combine(), strict=True):
            for key, value in expected.items():
                if isinstance(value, str):
                    self.assertEqual(actual[key], value)
                else:
                    self.assertTrue(math.isclose(float(actual[key]), value, rel_tol=1e-8))

    def test_budget(self):
        for r in read("combined.csv"):
            if r["schedule"] != "target":
                continue
            gross = float(r["slice_mW"])
            self.assertAlmostEqual(gross, float(r["pJ_per_payload_bit"])*5.3125, places=6)
            self.assertAlmostEqual(float(r["projected_512_W"]), gross*.064, places=7)
            self.assertAlmostEqual(float(r["projected_512_reader_mJ_per_4p25GB"]),
                                   gross*6.4, places=6)
            if r["path"] == "C":
                b, = [x for x in read("combined.csv") if x["path"] == "B"
                      and all(x[k] == r[k] for k in ("rc", "traffic", "schedule"))]
                self.assertAlmostEqual(gross - float(b["slice_mW"]),
                                       float(r["joint_delta_mW"]), places=6)
                self.assertGreater(gross, 15.625)

    def test_activity(self):
        power = read("digital/results/power.csv")
        self.assertEqual(len(power), 30)
        for r in power:
            self.assertGreater(int(r["vcd_pins"]), 3000)
            self.assertEqual(int(r["unannotated_pins"]), 0)
            fields = ["sequential_mW", "clock_mW", "combinational_mW"]
            self.assertAlmostEqual(sum(float(r[x]) for x in fields), float(r["total_mW"]), places=5)
            self.assertAlmostEqual(float(r["dynamic_mW"])+float(r["leakage_mW"]),
                                   float(r["total_mW"]), places=5)
            if r["corner"] == "ss" or r["schedule"] == "idle":
                self.assertFalse(r["pJ_bit"])
        data = read("digital/results/verification.csv")
        self.assertEqual(len(data), 17)
        self.assertEqual(sum(int(x["frame_errors"]) for x in data if x["stage"] == "gates"), 54)
        self.assertEqual(sum(int(x["mismatches"]) for x in data if x["stage"] == "gates"), 54)
        audit = (BASE / "digital/results/logs/crosscheck.log").read_text()
        self.assertEqual(audit.count("tx_mismatches=0  rx_mismatches=0"), 4)
        self.assertEqual(sum(map(int, re.findall(r"raw_bits_per_bus=(\d+)", audit))), 149920)

    def test_timing_and_geometry(self):
        times = read("digital/results/timing.csv")
        self.assertEqual(len(times), 7)
        for x in times:
            self.assertEqual(x["passes_reported_checks"] == "1", x["corner"] != "ss")
            if x["corner"] == "ss" and x["MHz"] == "1000":
                self.assertLess(float(x["setup_ns"]), 0)
        nets, layers = read("digital/results/wires.csv"), read("digital/results/layers.csv")
        self.assertEqual(len(nets), 974)
        for measure in ["length_um", "ground_pF"]:
            self.assertAlmostEqual(sum(float(r[measure]) for r in nets),
                                   sum(float(r[measure]) for r in layers))
        log = (BASE / "digital/results/logs/optimize.log").read_text()
        self.assertIn("ROUTED 1", log)
        self.assertEqual(re.findall(r"Number of violations = (\d+)", log)[-1], "0")

    def test_rx_window(self):
        sweep = read("analog/results.csv")
        lead = min(float(r["rx_data_before_ps"]) for r in sweep if r["path"] == "C"
                   and r["case"] == "estimated_wiring")
        self.assertEqual(math.ceil(1000-lead), 687)
        log = (BASE / "digital/results/logs/rxcheck.log").read_text()
        latest = log.split("LATEST_NS 0.687")[1].split("LATEST_NS")[0]
        self.assertIn("0.016623   slack (MET)", latest)

    def test_rom(self):
        rows = read("rom/rates.csv")
        self.assertEqual(len(rows), 24)
        for r in rows:
            self.assertAlmostEqual(float(r["payload_Gbps"]) * float(r["total_pJ_bit"]),
                                   float(r["enabled_total_mW"]), places=7)


if __name__ == "__main__":
    unittest.main()
