"""Check archived ngspice runs, stimulus, rail integration and capture logic."""
from collections import Counter
import csv
import hashlib
import unittest

import numpy as np

import analog as a


def records(name):
    with (a.HERE / name).open(newline='') as f:
        return list(csv.DictReader(f))


class TestAnalog(unittest.TestCase):
    def test_waveform_and_slot_sequence(self):
        # First column in the input CSV is 124, transmitted least-significant bit first.
        self.assertEqual(a.stream('random')[:10, 0].tolist(), [0, 1, 0, 0, 1, 1, 1, 1, 1, 0])
        for tag in ('random', 'quantized'):
            target = a.scheduled(tag, 'target').reshape(-1, 10, 8)
            active = target[:, 1, 0].astype(bool)
            self.assertEqual(len(target), 512)
            self.assertEqual(active.sum(), 425)
            self.assertEqual(target[~active].sum(), 0)
            np.testing.assert_equal(target[active].reshape(-1, 8), a.stream(tag, 425))
            self.assertAlmostEqual(425 * 64 / (512 * 10), 5.3125)

    def test_exact_decks(self):
        # Exact source decks are reconstructed from pinned payload bytes.
        hashes = {hashlib.sha256(a.netlist(c, p, b).encode()).hexdigest()
                  for c, p, tag, b in a.tasks()}
        hashes.update(hashlib.sha256(a.netlist(a.BASE, p, b, ctx).encode()).hexdigest()
                      for m, tag, p, start, b, ctx in a.chunks())
        ran = records('runs.csv')
        self.assertEqual(len(ran), len(hashes))
        self.assertEqual(hashes, {x['deck_sha256'] for x in ran})
        self.assertTrue(all(int(r['samples']) > 1000 and r['engine'] == 'ngspice-47' for r in ran))
        self.assertEqual((a.HERE / 'example.cir').read_text(),
                         a.netlist(a.BASE, 'C', a.stream('random')))

    def test_exact_power_units(self):
        # 3 mA at 1.2 V for 750 ps gives 2.7 pJ, including interpolated limits.
        t = np.array([0, 25, 89, 175, 710, 920, 1000])
        p = np.full((len(t), 1), 0.003 * 1.2)
        self.assertAlmostEqual(a.integrate(t, p, 111, 861)[0], 2.7)
        for r in records('results.csv') + records('chunks.csv'):
            p = sum(float(r[x+'_mW']) for x in a.RAILS)
            e = sum(float(r[x+'_pJ']) for x in a.RAILS)
            self.assertAlmostEqual(p, float(r['active_mW']), places=6)
            self.assertAlmostEqual(e * 1000 / float(r['duration_ps']), p, places=6)
            if int(r['verified_bits']):
                self.assertAlmostEqual(e / int(r['verified_bits']), float(r['active_pJ_bit']), 6)
                dynamic = (p - float(r['idle_mW'])) / float(r['verified_Gbps'])
                self.assertAlmostEqual(dynamic, float(r['dynamic_pJ_bit']), 6)

    def test_exact_schedule_totals(self):
        rows = records('schedule.csv')
        self.assertEqual(len(rows), 8)
        chunks = records('chunks.csv')
        for row in rows:
            mode = row['mode']
            pieces = [x for x in chunks if all(x[k] == row[k] for k in ('path', 'mode', 'traffic'))]
            self.assertEqual(int(row['verified_bits']), 27200)
            self.assertEqual(sum(int(p['verified_bits']) for p in pieces), 27200)
            self.assertEqual(int(row['guard_pass']), 1)
            self.assertEqual(float(row['verified_Gbps']), 5.3125 if mode == 'target' else 6.4)
            e = sum(float(p[r + '_pJ']) for r in a.RAILS for p in pieces)
            self.assertAlmostEqual(e / 27200, float(row['active_pJ_bit']), 6)
            self.assertAlmostEqual(e * 1000 / float(row['duration_ps']), float(row['active_mW']), 6)
            other = {x['path']: float(x['active_mW']) for x in rows if x['mode'] == mode
                     and x['traffic'] == row['traffic']}
            self.assertAlmostEqual(other['C']-other['B'], float(row['C_minus_B_mW']), 6)

    def test_numeric_convergence_and_invalid_frames(self):
        rows = records('results.csv')
        self.assertEqual(Counter(r['case'] for r in rows), Counter({c.name: 4 for c in a.CASES}))
        for p in 'BC':
            for tag in ('random', 'quantized'):
                r = {x['case']: x for x in rows if x['traffic'] == tag and x['path'] == p}
                power_ratio = float(r['typical']['active_mW']) / float(r['fine_step']['active_mW'])
                self.assertLess(abs(power_ratio-1), .01)
                self.assertEqual(r['slow_rate']['clock_on_target_mW'], '')
                if p == 'C':
                    self.assertEqual(r['hot_heavy']['guard_pass'], '0')
                    self.assertEqual(r['hot_heavy']['verified_bits'], '0')
                    self.assertEqual(r['hot_heavy']['active_pJ_bit'], '')
                self.assertEqual(r['estimated_wiring']['guard_pass'], '1')
                self.assertEqual(r['skew_and_load']['guard_pass'], '1')
                self.assertLess(float(r['skew_and_load']['rx_data_before_ps']),
                                float(r['typical']['rx_data_before_ps']) - 100)

    def test_archived_first_frame(self):
        frame = np.loadtxt(a.HERE / 'frame.csv', delimiter=',', skiprows=1)
        t = frame[:, 0]
        edges = a.rising(t, frame[:, -1] / 1.2)
        self.assertEqual(len(edges), 10)
        bits = np.stack([np.interp(edges, t, x) > .6 for x in frame[:, 14:22].T], axis=1)
        np.testing.assert_equal(bits, a.stream('random')[:10])
        self.assertLess(np.mean(frame[:, 1]), 0)


if __name__ == '__main__':
    unittest.main()
