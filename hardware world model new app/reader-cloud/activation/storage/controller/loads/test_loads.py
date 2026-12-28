"""Check the public summaries independently of the physical toolchain."""
import csv
from pathlib import Path
import statistics
import unittest

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open() as file:
        return list(csv.DictReader(file))


class Loads(unittest.TestCase):
    def test_controller(self):
        raw = read('ports.csv')
        self.assertEqual([int(r['port']) for r in raw], list(range(1408)))
        rows = read('loads.csv')
        self.assertEqual(len(rows), 9)
        for r in rows:
            caps = sorted(float(x[r['corner']+'_fF']) for x in raw)
            for k,v in [('min',caps[0]), ('max',caps[-1]), ('p50',statistics.median(caps)),
                        ('p95',caps[1337]), ('mean',statistics.mean(caps))]:
                self.assertAlmostEqual(float(r['internal_fF_'+k]),v)

    def test_external(self):
        for r in read('loads.csv'):
            V = {'tt':1.2, 'ss':1.08, 'ff':1.32}[r['corner']]
            pJ = .25*V*V*float(r['total_fF_mean'])/1000
            self.assertAlmostEqual(pJ,float(r['random_total_pJ_bit']))
            self.assertAlmostEqual(pJ-.25*V*V*float(r['internal_fF_mean'])/1000,
                                   float(r['random_wire_pJ_bit']))
            self.assertEqual(int(r['outside_grid']),182 if r['placement']=='one_side' else 0)
            if r['placement'] != 'two_sides':
                external = float(r['wire_um_mean'])*.19249
                self.assertAlmostEqual(external+float(r['internal_fF_mean']),float(r['total_fF_mean']))

    def test_sta(self):
        rows = read('setup.csv')
        self.assertEqual(len(rows),15)
        old = {r['corner']:r for r in read('../corner.csv')
               if r['layout']=='split16' and r['ceb_fF']=='20'}
        for r in rows:
            self.assertGreater(float(r['q_setup_ns']),0)
            self.assertEqual(int(r['pin_violations']),0)
            k = r['corner']
            self.assertEqual(float(r['total_setup_ns']),float(old[k]['setup_ns']))
            if r['placement']=='reference':
                self.assertEqual(float(r['q_setup_ns']),float(old[k]['q_slack_ns']))
            else:
                placement = r['placement'].removesuffix('_slow')
                ref, = (q for q in read('loads.csv') if q['placement']==placement and q['corner']==k)
                self.assertEqual(int(ref['outside_grid']),0)
                self.assertGreaterEqual(float(r['late_ns']),float(ref['max_arrival_ns']))
                self.assertGreaterEqual(float(r['slew_ns']),float(ref['max_slew_ns']))


if __name__=='__main__':
    unittest.main()
