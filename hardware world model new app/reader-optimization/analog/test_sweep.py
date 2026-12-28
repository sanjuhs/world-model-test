"""Check direct ngspice decks, payload fairness, timing and power arithmetic."""
import csv
import hashlib
import unittest

import numpy as np

import sweep as s


def rows(name):
    with (s.HERE / name).open() as f:
        return list(csv.DictReader(f))


class TestSharing(unittest.TestCase):
    def test_archived_decks(self):
        for cases, file in [([*s.main_cases(), *s.narrow_cases(), *s.wider_cases()], 'results.csv'),
                            (list(s.confirmation_cases()), 'confirmation.csv'),
                            (list(s.late_cases()), 'late.csv')]:
            data = rows(file)
            self.assertEqual(len(data), len(cases))
            for case, r in zip(cases, data):
                net = s.deck(case)
                self.assertEqual(hashlib.sha256(net.encode()).hexdigest(), r['deck_sha256'])
                self.assertEqual(net.count('\nCpair'), case.lanes)
                self.assertEqual(net.count('\nXta'), case.lanes + 1)
                self.assertEqual(net.count('\nXra'), case.lanes + 1)
                self.assertIn(f'Cout{case.lanes} o{case.lanes} 0 {25*case.lanes//8}f', net)

    def test_disjoint(self):
        for c in s.confirmation_cases():
            if not c.disjoint:
                continue
            parts = []
            for group in range(c.lanes // 8):
                bits, active = s.traffic(c, group)
                part = bits.reshape(-1, 10, 8)
                self.assertEqual(part[~active].sum(), 0)
                parts.append(part[active])
            trace = np.concatenate(parts).reshape(-1, 8)
            np.testing.assert_array_equal(trace, s.base.stream(c.traffic, 40))

    def test_rail_work(self):
        for row in rows('results.csv') + rows('confirmation.csv') + rows('late.csv'):
            occupied = int(row['occupied_slots'])
            slots, n = int(row['slots']), int(row['lanes'])
            self.assertEqual(int(row['offered_bits']), occupied*n*8)
            total = 0
            for rail in s.RAILS:
                e1 = float(row[rail + '_occupied_pJ'])
                e0 = float(row[rail + '_idle_pJ'])
                expected = (425 * e1 / occupied + 87 * e0 / (slots - occupied)) / 5120
                self.assertAlmostEqual(float(row[rail + '_mW']), expected, 6)
                total += expected
            self.assertAlmostEqual(total, float(row['target_mW']), 6)
            self.assertAlmostEqual(8*total/n, float(row['target_mW_per8']), 6)
            if int(row['verified_bits']):
                self.assertEqual(int(row['verified_bits']), n*occupied*8)
                self.assertAlmostEqual(total/(n*.8*425/512), float(row['target_pJ_bit']), 6)
            else:
                self.assertEqual(row['target_pJ_bit'], '')
                self.assertEqual(row['guard_pass'], '0')
            if float(row['swing_V']) < 1.08:
                self.assertEqual(row['qualified'], '0')

    def test_timing_and_resolution(self):
        results = rows('results.csv')
        for r in results:
            if int(r['lanes']) == 64 and r['design'] == 'nominal' and float(r['swing_V']) == .8:
                self.assertEqual(r['rx_clock_ok'], '0')
        for r in rows('confirmation.csv'):
            self.assertEqual(r['guard_pass'], '1')
            if not int(r['disjoint']):
                base = next(p for p in results if all(p[k] == r[k] for k in (
                    'lanes','swing_V','traffic','design','path')))
                self.assertLess(abs(float(base['target_mW']) / float(r['target_mW']) - 1), .01)

    def test_launch_sensitivity(self):
        for r in rows('late.csv'):
            self.assertEqual(r['guard_pass'], '1')
            self.assertIn(int(r['launch_skew_ps']), (200,) if r['lanes'] == '32' else (250, 300))
            prior = next(x for x in rows('results.csv') if all(x[k] == r[k] for k in
                         ('design','lanes','swing_V','path','traffic')))
            diff = float(prior['rx_data_before_ps']) - float(r['rx_data_before_ps'])
            self.assertAlmostEqual(diff, float(r['launch_skew_ps']) - 165, delta=8)

    def test_fixed_subtraction(self):
        pairs = rows('pairs.csv')
        self.assertEqual(len(pairs), 14)
        for r in pairs:
            extra = float(r['C_mW_per8']) - float(r['B_mW_per8'])
            self.assertAlmostEqual(extra, float(r['C_minus_B_mW_per8']), 6)
            if int(r['guard_pass']):
                self.assertAlmostEqual(extra / 5.3125, float(r['C_minus_B_pJ_bit']), 6)


if __name__ == '__main__':
    unittest.main()
