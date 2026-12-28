"""Fast checks of trace packing, block boundaries, accounting and saved reports."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


def results(name):
    with (ROOT / "results" / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


class DotTests(unittest.TestCase):
    def test_reference_and_scale_boundaries(self):
        # Recover independently scaled 64-element blocks from the running
        # sum every eighth beat. Scaling is a software identity only.
        with tempfile.TemporaryDirectory() as work:
            subprocess.run([sys.executable, ROOT / "vectors.py"], cwd=work, check=True)
            inputs = {}
            for mode in ("random", "correlated"):
                inputs[mode] = []
                words = (Path(work) / (mode + ".hex")).read_text().splitlines()
                self.assertEqual(len(words), 2048)
                for n, word in enumerate(words):
                    if n % 512 == 0:
                        previous = running = scalar = blockwise = 0
                    weights = [(int(c, 16) ^ 8) - 8 for c in word[:8]]
                    x = bytes.fromhex(word[8:24])
                    inputs[mode].append(x)
                    beat = sum(w * ((b ^ 128) - 128) for w, b in zip(weights, x))
                    running += beat
                    expected = int.from_bytes(bytes.fromhex(word[24:]), "big", signed=True)
                    self.assertEqual(expected, running)
                    scale = (n // 8 % 13 + 1) / 16
                    scalar += scale * beat
                    if n % 8 == 7:
                        blockwise += (expected - previous) * scale
                        previous = expected
                        self.assertEqual(blockwise, scalar)
            self.assertEqual(inputs["random"], inputs["correlated"])

    def test_trial_accounting(self):
        verification = results("verification")
        self.assertEqual(len(verification), 6)
        for row in verification:
            self.assertEqual(row["status"], "PASS")
            active = row["traffic"] != "idle"
            self.assertEqual(int(row["MACs"]), int(row["cycles"]) * 8 * active)
        power = results("power")
        self.assertEqual(len(power), 9)
        for row in power:
            total = float(row["total_mW"])
            for groups in [("sequential", "combinational", "clock"),
                           ("internal", "switching", "leakage")]:
                self.assertAlmostEqual(total, sum(float(row[g + "_mW"]) for g in groups),
                                       places=5)
            if row["traffic"] == "idle" or row["timing_ok"] == "0":
                self.assertEqual(row["pJ_MAC"], "")
            else:
                # 2048 cycles × 4 ns. mW × ns = pJ.
                self.assertAlmostEqual(float(row["pJ_MAC"]), total * 8192 / 16384)

    def test_ideal_replication(self):
        rate = {row["traffic"]: float(row["pJ_MAC"]) for row in results("power")
                if row["corner"] == "tt" and row["traffic"] != "idle"}
        for r in results("scale"):
            self.assertEqual(int(r["GMAC_s"]), 8 * int(r["tokens_s"]))
            self.assertEqual(int(r["engines"]) * 2, int(r["GMAC_s"]))
            self.assertAlmostEqual(float(r["compute_mJ_token"]), 8 * rate[r["traffic"]])
            self.assertAlmostEqual(float(r["compute_mW"]),
                                   float(r["compute_mJ_token"]) * int(r["tokens_s"]))
