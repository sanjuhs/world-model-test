import csv
from pathlib import Path
import unittest

from vectors import exact_scaled, replay

HERE = Path(__file__).resolve().parent


def load(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


class Check(unittest.TestCase):
    def test_scales(self):
        self.assertEqual(exact_scaled(65536, 0x7bff), (65536*2047,30))
        self.assertEqual(exact_scaled(-65024, 1), (-65024,1))
        self.assertEqual(exact_scaled(65536, 0x3c00), (65536*1024,15))

    def test_payload_flip_commits(self):
        for pipelined in (False, True):
            observations = []
            for mode in ("quantized","silent_flip"):
                rows, _, facts = replay(mode,pipelined)
                self.assertEqual(facts["commits"],4)
                observations.append([r[13:] for r in rows if r[12]])
            a,b = observations
            self.assertEqual(len(a),256)
            self.assertNotEqual(a[0],b[0])
            self.assertEqual(a[1:],b[1:])

    def test_budget(self):
        rows = load("power.csv")
        self.assertEqual(len(rows),60)
        for r in rows:
            nominal = int(r["MACs"])*float(r["MHz"])/1000/int(r["cycles"])
            self.assertAlmostEqual(float(r["offered_GMAC_s"]),nominal,places=7)
            if nominal:
                self.assertAlmostEqual(float(r["pJ_offered_MAC"])*nominal,float(r["total_mW"]),places=6)
            if r["variant"] in ("repaired","guarded","third"):
                self.assertEqual(r["timing_ok"],"1")
        for key,count in (("power.csv",60),("bridge.csv",27)):
            rows = load(key)
            self.assertEqual(len(rows),count)
            for r in rows:
                ok = min(float(r["setup_ns"]),float(r["hold_ns"]))>=0 and int(r["pin_violations"])==0
                self.assertEqual(int(r["timing_ok"]),ok)
                self.assertAlmostEqual(float(r["total_mW"]),sum(float(r[k+"_mW"]) for k in
                                      ("internal","switching","leakage")),places=5)
        for r in load("arrival.csv"):
            self.assertGreaterEqual(float(r["rx_min_ns"]),.20)
            self.assertLessEqual(float(r["rx_max_ns"]),.85)


if __name__ == "__main__":
    unittest.main()
