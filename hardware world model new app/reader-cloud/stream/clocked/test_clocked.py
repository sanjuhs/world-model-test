import csv
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / (name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class Clocked(unittest.TestCase):
    def test_reference_and_units(self):
        table = rows('power')
        self.assertEqual(len(table),180)
        levels = {(r['method'],r['variant'],r['corner'],r['activity']):float(r['total_mW'])
                  for r in table}
        self.assertEqual(len(levels),180)
        old = {(r['corner'],r['activity']):float(r['total_mW']) for r in rows('../power')
               if r['variant']=='third'}
        for r in table:
            method,layout,c,mode=(r[k] for k in ['method','variant','corner','activity'])
            value=levels[method,layout,c,mode]
            self.assertGreater(int(r['annotated_pins']),38000)
            self.assertAlmostEqual(value,sum(float(r[k]) for k in
                ('internal_mW','switching_mW','leakage_mW')),delta=.00003)
            if layout=='plain':
                self.assertAlmostEqual(value,old[c,mode],delta=.0001)
            if mode!='quiet':
                self.assertAlmostEqual(float(r['pJ_offered_MAC']),value*274*6/8192,places=7)
                inc=value-levels[method,layout,c,'quiet']
                self.assertAlmostEqual(float(r['increment_pJ_MAC']),inc*274*6/8192,places=7)
            if layout.endswith('_initial') and c=='ff':
                self.assertLess(float(r['hold_ns']),0)
            else:
                self.assertEqual(r['timing_ok'],'1')
        self.assertLess(levels['vcd_clock','tap16','tt','quiet'],1.3)
        self.assertGreater(levels['default','tap16','tt','quiet'],5.8)

    def test_waveforms(self):
        data=rows('edges')
        self.assertEqual(len(data),30)
        for r in data:
            gated=0 if r['variant']=='plain' else (760 if r['variant'].startswith('split') else 1835)
            # Two 137-cycle frames contain 16 metadata updates, 256 weight
            # beats and 128 scaled outputs, at steady state.
            events=0 if not gated or r['activity']=='quiet' else 16*(144+3*120)
            if gated==1835 and r['activity']!='quiet':
                events+=256*(160+384+208+112)+128*(34+34+35+45+63)
            self.assertEqual(int(r['gated_flops']),gated)
            self.assertEqual(int(r['gated_rises']),events)
            self.assertEqual(int(r['all_flop_rises']),events+(2022-gated)*274)
            self.assertEqual(int(r['full_clock_rises']),2022*274)
            cap=8 if '8' in r['variant'] else 16
            self.assertLessEqual(int(r['max_fanout']),cap)

    def test_replays(self):
        oracle={r['mode']:int(r['cycles']) for r in rows('../verification')}
        checks=rows('replays')
        self.assertEqual(len({(r['variant'],r['pattern']) for r in checks}),100)
        for r in checks:
            self.assertEqual(r['passed'],'1')
            self.assertEqual(int(r['cycles']),oracle[r['pattern']])

    def test_interface(self):
        data=rows('windows')
        self.assertEqual(len(data),90)
        for r in data:
            for key in ('x_setup_ns','x_hold_ns','setup_ns','hold_ns'):
                self.assertGreater(float(r[key]),0)
            self.assertEqual(int(r['pin_violations'])+int(r['pulse_or_gate_violations']),0)
            if r['variant']!='plain':
                self.assertGreater(min(float(r[k]) for k in ('gate_setup_ns','gate_hold_ns')),0)
            if r['variant']=='tap16':
                self.assertGreater(float(r['take_min_ns']),.10)
                self.assertLess(float(r['take_max_ns']),3.5)
                self.assertLess(float(r['take_slew_ns']),.15)
        for r in rows('setup_only'):
            self.assertGreater(float(r['take_before_ns']),3.5)
            self.assertLess(float(r['take_after_ns']),3.5)
            self.assertLess(float(r['hold_ns']),0)


if __name__=='__main__':
    unittest.main()
