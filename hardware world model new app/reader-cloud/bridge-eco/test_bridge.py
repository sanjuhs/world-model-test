import csv
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


class Bridge(unittest.TestCase):
    def test_power(self):
        runs=read("bridge.csv")
        self.assertEqual(len(runs),36)
        for r in runs:
            self.assertGreater(int(r["annotated_pins"]),5000)
            self.assertAlmostEqual(float(r["total_mW"]),sum(float(r[k+"_mW"]) for k in
                                   ("internal","switching","leakage")),places=5)
            self.assertEqual(int(r["input_cycles"]),1644 if r["activity"]=="quiet" else 822)

    def test_timing(self):
        for r in read("bridge.csv"):
            passed=(min(float(r["setup_ns"]),float(r["hold_ns"]))>=0 and
                    not int(r["pin_violations"]))
            self.assertEqual(passed,bool(int(r["timing_ok"])))
            if r["corner"]=="ss":
                self.assertEqual(passed,r["variant"]=="retimed")
            if r["variant"]=="retimed":
                self.assertTrue(passed)

    def test_margin(self):
        rows=read("margin.csv")
        self.assertEqual(len(rows),14)
        typical=next(r for r in read("bridge.csv") if r["variant"]=="retimed" and
                     r["corner"]=="ss")
        for r in rows:
            if r["phase_ps"]=="1000":
                pressure=200-int(r["input_min_ps"])
                for key in ("setup","hold"):
                    self.assertAlmostEqual(float(r[key+"_ps"])+pressure,
                                           1000*float(typical[key+"_ns"]),places=3)
            ok=min(float(r["setup_ps"]),float(r["hold_ps"]))>=0
            self.assertEqual(int(r["pass_sta"]),int(ok))
        self.assertEqual(next(r["pass_sta"] for r in rows if r["phase_ps"]=="900"),"0")


if __name__=="__main__":
    unittest.main()
