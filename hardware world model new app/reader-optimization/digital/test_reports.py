"""Fast consistency checks for the archived power, timing and functional reports."""
import csv
from pathlib import Path
import re
import unittest


HERE = Path(__file__).resolve().parent


class Reports(unittest.TestCase):
    def test_saved_simulations(self):
        with (HERE / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({(x["lanes"], x["corner"], x["traffic"]) for x in rows}), 12)
        for row in rows:
            n = int(row["lanes"])
            checks = (HERE / "logs" / f"build_{n}.log").read_text()
            report = (HERE / "logs" / f"{row['corner']}_{n}.log").read_text()
            tag = row["traffic"]
            bits = int(row["verified_bits"])
            self.assertEqual(bits, n * 425 * 8)
            mark = f"PASS lanes={n} tag={tag} slots=512 received=425 verified_bits={bits}"
            self.assertEqual(checks.count(mark), 2)
            self.assertEqual(float(row["payload_Gbps"]), bits / 5120)
            self.assertAlmostEqual(float(row["pJ_bit"]) * bits / 5120, float(row["total_mW"]), places=6)
            activity = report.split("ACTIVITY " + tag + "\n")[1].split("ACTIVITY")[0]
            self.assertRegex(activity, r"unannotated\s+0\n")
            power = re.search(r"^Total\s+(.+)$", activity, re.M)[1].split()
            for k, v in zip(("internal_mW", "switching_mW", "leakage_mW", "total_mW"), power):
                self.assertAlmostEqual(float(v)*1000, float(row[k]), places=6)
            for key, kind in (("setup_ns", "max"), ("hold_ns", "min")):
                self.assertAlmostEqual(float(row[key]), float(
                    re.search(f"worst slack {kind} ([-.0-9]+)", report)[1]))
            limits = re.findall(r"^\S+\s+[.\d]+\s+[.\d]+\s+[-.\d]+\s+\(VIOLATED\)$", report, re.M)
            self.assertEqual(int(row["violations"]), len(limits))


if __name__ == "__main__":
    unittest.main()
