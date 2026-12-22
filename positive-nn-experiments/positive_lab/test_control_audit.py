import math
import unittest

from . import control_audit as audit


class ControlChecks(unittest.TestCase):
    def test_paired_directions(self):
        def x(n):
            return dict(val4=n, test_ce=2*n, stages=[n+i for i in range(4)])
        ref = [x(1), x(3), x(8)]
        change = audit.compare(ref, [x(3), x(4), x(2)])
        self.assertEqual(change["val4"], [2, 1, -6])
        self.assertEqual(change["test_ce"], [4, 2, -12])
        self.assertEqual(change["stage_ce"], [-1]*4)
        with self.assertRaises(ValueError):
            audit.compare(ref, ref[:2])

    @staticmethod
    def _result():
        def stats(n):
            return dict(tokens=n, nll=n*2, ce=2., ppl=math.exp(2), accuracy=.25, correct=n//4)
        def stage(n):
            return dict(all=stats(n*2), prose=stats(n), exercises=stats(n))
        sizes = [4, 8, 12, 16]
        record = dict(stages={str(i):stage(n) for i,n in enumerate(sizes, 1)}, aggregate=stage(sum(sizes)))
        manifest = dict(parts={f"test_{i}":dict(tokens=2*n) for i,n in enumerate(sizes, 1)},
                        totals=dict(test=dict(tokens=sum(sizes)*2)))
        return record, manifest

    def test_aggregate_checks(self):
        audit.verify_scores(*self._result())
        for field in ("ppl", "accuracy", "ce", "correct", "tokens", "nll"):
            record, manifest = self._result()
            record["stages"]["1"]["prose"][field] += 1
            with self.assertRaises(ValueError, msg=field):
                audit.verify_scores(record, manifest)
            record, manifest = self._result()
            record["aggregate"]["all"][field] += 1
            with self.assertRaises(ValueError, msg=field):
                audit.verify_scores(record, manifest)
