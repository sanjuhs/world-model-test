"""Archive tests, no external models or tools required."""
import csv
from pathlib import Path
import unittest

src=Path(__file__).resolve().parent


def rows(name):
    with (src/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


class PredictiveController(unittest.TestCase):
    def test_replay(self):
        previous={r['pattern']:r for r in rows('../../activation/storage/issued/power')
                  if r['build']=='early' and r['corner']=='tt'}
        traces=rows('activity')
        self.assertEqual(set(previous),{r['mode'] for r in traces})
        for r in traces:
            ref=previous[r['mode']]
            for k in ('complete_reads','checked_vectors','rising_Q','meter_bits'):
                self.assertEqual(r[k],ref[k])
            self.assertEqual(int(r['duration_ps']),548*6000)
            self.assertEqual(int(r['gated_ff_rises']),int(ref['sink_edges']))
            self.assertEqual(int(r['all_ff_rises']),50*548+int(ref['sink_edges']))
            self.assertEqual(int(r['gated']),30*16)

    def test_energy(self):
        p={(r['profile'],r['method'],r['pattern']):r for r in rows('power')}
        self.assertEqual(len(p),60)
        for (profile,method,mode),r in p.items():
            total=float(r['total_mW'])
            self.assertAlmostEqual(total,sum(float(r[k+'_mW']) for k in ('internal','switch','leak')),delta=1e-6)
            if mode!='quiet':
                idle=float(p[profile,method,'quiet']['total_mW'])
                delta_pJ=(total-idle)*548*6
                self.assertAlmostEqual(delta_pJ/384,float(r['incremental_pJ_read']))
                self.assertAlmostEqual(delta_pJ/49152,float(r['incremental_pJ_bit']))
        for r in rows('activity'):
            # A 7 fF increment on X alone. Fault is static in all checked replays.
            a,b=[float(p[tag,'vcd_clock',r['mode']]['switch_mW']) for tag in ('base','medium')]
            expected_W=.5*7e-15*.7**2*int(r['x_flips'])/(548*6e-9)
            self.assertAlmostEqual((b-a)*1e-3,expected_W,delta=1e-9)

    def test_corners(self):
        screens=rows('timing')
        self.assertEqual(len(screens),42)
        safe={r['profile'] for r in screens}
        for r in screens:
            key=r['profile'],r['corner']
            x,=[p for p in rows('ports') if (p['profile'],p['corner'])==key and p['port']=='x']
            self.assertEqual(int(x['width']),288)
            eligible=(min(float(r['setup_ps']),float(r['hold_ps']))>=0 and not int(r['rule_violations'])
                      and max(float(r['worst_output_slew_ps']),float(r['q_slew_ps']))<=320
                      and float(x['slew_max_ps'])<=300)
            self.assertEqual(int(r['screen_ok']),int(eligible))
            if not eligible:
                safe.discard(r['profile'])
        self.assertEqual(safe,{'local','localguard','linked'})
        for r in rows('power'):
            self.assertEqual(int(r['all_corners_ok']),int(r['profile'] in safe))
        self.assertTrue(all(int(r['fits']) for r in rows('links')))
        self.assertEqual(len(rows('links')),12)


if __name__=='__main__':
    unittest.main()
