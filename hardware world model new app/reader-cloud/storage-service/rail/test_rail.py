"""Check archived transient tables offline and reproduce exact numerical decks."""
import hashlib
import csv
import unittest

from calendar_checks import verify,expected
from sweep import cases
from rail import READ,FLOOR,CEILING,SRC,deck


def archived(name):
    with (SRC/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class Handoff(unittest.TestCase):
    def test_events(self):
        reference=archived('events')
        for p in ['local4','serial','sync','quiet']:
            rows=[r for r in reference if r['policy']==p]
            self.assertEqual(len(rows),48)
            self.assertEqual(sum(int(r['reads']) for r in rows),1480)
            for a,b in zip(rows,verify(p),strict=True):
                self.assertEqual(a,{k:'' if v is None else str(v) for k,v in b.items()})
        seq=[t for _,t in expected()]
        self.assertEqual([i for i in range(-348,24,2) if i not in seq],[-228])

    def test_charge_and_screen(self):
        for case,row in zip(cases(),archived('results'),strict=True):
            self.assertEqual(row['sha256'],hashlib.sha256(deck(case).encode()).hexdigest())
            self.assertEqual(int(row['reads']),1480)
            self.assertEqual(float(row['duration_ns']),376)
            self.assertAlmostEqual(float(row['nominal_pJ']),READ*case.charge)
            low=min(float(row[k]) for k in ['ready_min_V','rail_min_V'])
            high=max(float(row[k]) for k in ['ready_max_V','rail_max_V'])
            m=1000*min(low-FLOOR,CEILING-high)
            self.assertAlmostEqual(m,float(row['margin_mV']),places=5)
            self.assertEqual(int(row['pass_screen']),int(m>=0))
            self.assertGreaterEqual(float(row['read_min_V']),low-1e-8)
            self.assertAlmostEqual(float(row['read_min_V']),min(float(row[k]) for k in
                ['pre_min_V','overlap_min_V','after_swap_min_V']))
            cluster=[q for q in archived('trace') if q['id']==row['sha256'][:12]]
            self.assertTrue(any(abs(float(q['time_ns'])-float(row['worst_ready_ns']))<1e-6 for q in cluster))

    def test_resolution(self):
        rows=archived('results')
        for policy in ['local4','serial']:
            r=[p for p in rows if p['policy']==policy and p['network']=='low' and float(p['pulse_ns'])==1]
            self.assertEqual({int(p['step_ps']) for p in r},{4,8})
            self.assertEqual(r[0]['pass_screen'],r[1]['pass_screen'])
            self.assertLess(abs(float(r[0]['margin_mV'])-float(r[1]['margin_mV'])),.1)


if __name__=='__main__':
    unittest.main()
