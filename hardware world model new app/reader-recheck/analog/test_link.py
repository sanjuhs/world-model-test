import csv
import unittest

import numpy as np

import launch
import retime
import link


def read(name):
    with (link.HERE / name).open() as f:
        return list(csv.DictReader(f))


class SplitLinkTest(unittest.TestCase):
    def test_bytes(self):
        with link.base.PAYLOADS.open() as f:
            raw = list(csv.DictReader(f))
        for c in list(link.cases()) + list(link.extra()) + list(launch.sweep()):
            subset = [r for r in raw if r['traffic'] == c.traffic][c.byte_index:c.byte_index+c.nbytes]
            words = [[int(r[f'lane{i}']) for i in (c.lane, c.lane+1)] for r in subset]
            bits = link.payload(c)
            self.assertEqual(bits.shape, (64, 2))
            np.testing.assert_array_equal(np.packbits(bits, axis=0, bitorder='little'), words)

    def test_meter(self):
        t = np.array([0., 1., 7., 50., 100.])
        # 1.2 V at 2 mA for 50 ps gives 120 fJ.
        fJ = link.base.integrate(t, np.full((5, 1), .002*1.2), 2, 52)[0]*1e3
        self.assertAlmostEqual(fJ, 120)
        for name in ('results.csv', 'variants.csv', 'launch.csv', 'retime.csv'):
            for r in read(name):
                fJ = sum(float(r[k+'_fJ']) for k in (*link.RAILS, 'mux_core'))
                self.assertAlmostEqual(fJ, float(r['total_fJ']), delta=1e-5)
                self.assertAlmostEqual(fJ*float(r['gbps'])/1000, float(r['lane_mW']), delta=1e-7)

    def test_decisions(self):
        for name, gen in [('results.csv', link.cases), ('variants.csv', link.extra), ('launch.csv', launch.sweep), ('retime.csv', retime.sweep)]:
            rows = read(name)
            self.assertEqual(len(rows), len(list(gen())))
            for r, c in zip(rows, gen()):
                bits = link.payload(c)
                self.assertEqual(int(r['checked']), bits.size)
                self.assertEqual(int(r['transitions']), (np.roll(bits,1,axis=0) != bits).sum())
                self.assertEqual(int(r['verified_bits']), bits.size if int(r['errors']) == 0 else 0)
                passes = not int(r['errors']) and not int(r['guard_errors']) and float(r['pad_margin_mV']) >= 25
                self.assertEqual(int(r['pass_screen']), int(passes))
                self.assertEqual(r['mux'] == 'True', float(r['mux_core_fJ']) > 0)

    def test_capture(self):
        rows = read('results.csv')
        paired = read('capture.csv')
        self.assertEqual(len(rows), len(paired))
        for r, p in zip(rows, paired):
            self.assertEqual(r['errors'], p['pair_errors'])
            if int(r['pass_screen']):
                self.assertGreater(float(p['before_rise_ps']), 0)
                self.assertGreater(float(p['after_rise_ps']), 0)
        self.assertAlmostEqual(float(paired[0]['before_rise_ps']), 321, delta=3)
        self.assertAlmostEqual(float(paired[0]['after_rise_ps']), 150, delta=3)

    def test_delay_stress(self):
        rows = read('results.csv')
        self.assertTrue(any(int(r['errors']) for r in rows if r['gbps']=='3' and r['pF']=='3.2'))
        self.assertTrue(any(not int(r['errors']) and not int(r['pass_screen']) for r in rows))
        mux = read('variants.csv')
        self.assertTrue(any(int(r['errors']) for r in mux if r['skew_ps']=='50'))
        self.assertEqual(sum(int(r['pass_screen']) for r in mux if r['skew_ps']=='-100'), 2)

    def test_steps(self):
        for fine in (r for r in read('variants.csv') if r['series']=='fine'):
            normal = next(r for r in read('results.csv') if r['pF']==fine['pF'])
            self.assertLess(abs(float(normal['total_fJ'])/float(fine['total_fJ']) - 1), .001)
            self.assertLess(abs(float(normal['pad_margin_mV'])-float(fine['pad_margin_mV'])), .5)

    def test_wave(self):
        w = np.genfromtxt(link.HERE / 'first-byte.csv', delimiter=',', names=True)
        self.assertTrue(np.all(np.diff(w['ps'])>0))
        for key in ('ce_V', 'co_V'):
            edges = link.base.rising(w['ps'], 1-w[key]/1.2)
            self.assertEqual(len(edges), 4)


if __name__ == '__main__':
    unittest.main()
