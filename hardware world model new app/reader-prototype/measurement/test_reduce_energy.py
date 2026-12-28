"""Synthetic arithmetic fixtures only. No instrument or hardware data."""
import csv
import io
from pathlib import Path
import unittest

from reduce_energy import FIELDS, summarize


def synthetic(paths="BC"):
    rows = []
    for p in (1, 2):
        for path in paths:
            offset = {"A": 0, "B": 1, "C": 1 + 2 * p}[path]
            run = [p, path, "synthetic", "fake-cal"]
            for t, v, i in [(0, 1, 1), (1000, 2, 2), (4000, 3, 1)]:
                counts = [1010, 1000, 10, 1] if t == 4000 else [0] * 4
                rows.append(run + ["active", t, v, i, 1, 1 + offset, 1000] + counts)
            for t in (0, 2000):
                rows.append(run + ["quiet", t, 1, 1, 1, 1 + .5 * (path == "C"),
                                   1000, 0, 0, 0, 0])
    return rows


def reduce_rows(rows):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(FIELDS)
    writer.writerows(rows)
    stream.seek(0)
    return summarize(stream)


class TestEnergy(unittest.TestCase):
    def test_trapezoids_both_rails_and_verified_denominator(self):
        result = reduce_rows(synthetic())
        run = result["runs"]["1"]["B"]
        # Source power 1, 4 and 3 W. Nonuniform spacing of 1 and 3 ns.
        self.assertEqual(run["active"]["source_pJ"], 2500 + 10500)
        self.assertEqual(run["active"]["sink_pJ"], 8000)
        self.assertEqual(run["verified_Gbps"], 250)
        self.assertEqual(run["total_pJ_bit"], 21)
        self.assertEqual(run["dynamic_pJ_bit"], 13)
        self.assertEqual(run["error_events"], 1)
        self.assertEqual(set(result["deltas"]), {"C-B"})

    def test_paired_repeatability_and_local_baseline(self):
        deltas = reduce_rows(synthetic("ABC"))["deltas"]
        joint = deltas["C-B"]
        self.assertEqual(joint["total_pJ_bit"]["by_pair"], {"1": 8, "2": 16})
        self.assertEqual(joint["total_pJ_bit"]["mean"], 12)
        self.assertEqual(joint["dynamic_pJ_bit"]["mean"], 10)
        self.assertAlmostEqual(joint["dynamic_pJ_bit"]["sample_sd"], 32**.5)
        self.assertAlmostEqual(joint["dynamic_pJ_bit"]["standard_error"], 4)
        self.assertEqual(deltas["C-A"]["total_pJ_bit"]["mean"], 16)
        self.assertEqual(deltas["B-A"]["total_pJ_bit"]["mean"], 4)

    def test_bracketed_baseline(self):
        rows = synthetic()
        for row in list(rows):
            if row[4] == "quiet":
                row[4] = "quiet_before"
                after = row.copy()
                after[4] = "quiet_after"
                after[9] += 2
                rows.append(after)
        run = reduce_rows(rows)["runs"]["1"]["B"]
        self.assertEqual(run["quiet_W"], 3)
        self.assertEqual(run["dynamic_pJ_bit"], 9)
        with self.assertRaises(ValueError):
            reduce_rows(rows[:-2])

    def test_reject_unmatched_and_malformed_data(self):
        for index, key, value in [
            (0, "workload", "other"), (0, "calibration_id", ""),
            (1, "source_V", "nan"), (1, "sink_A", "inf"),
            (1, "t_ps", 0), (2, "t_ps", 4001), (2, "discarded_bits", -1),
            (2, "attempted_bits", 1000), (4, "error_events", 1),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                rows = synthetic()
                rows[index][FIELDS.index(key)] = value
                reduce_rows(rows)

    def test_incomplete_replay_or_pair(self):
        rows = synthetic()
        rows[2][-4:] = [1000, 990, 10, 1]
        for bad in [rows, synthetic()[:-2], synthetic()[:10], synthetic("ABC")[5:]]:
            with self.assertRaises(ValueError):
                reduce_rows(bad)

    def test_blank_template_is_not_a_measurement(self):
        with Path(__file__).with_name("capture.csv").open() as f:
            self.assertEqual(next(csv.reader(f)), FIELDS)
            f.seek(0)
            with self.assertRaisesRegex(ValueError, "nonempty"):
                summarize(f)
