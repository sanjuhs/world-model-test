from pathlib import Path
import csv
import unittest

HERE=Path(__file__).resolve().parent


def table(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


class Activation(unittest.TestCase):
    def test_power(self):
        for name in ('power.csv','driven_power.csv'):
            rows=table(name)
            self.assertEqual(len(rows),54)
            for r in rows:
                quiet,=[s for s in rows if s['banks']==r['banks'] and
                        s['corner']==r['corner'] and s['mode']=='quiet']
                self.assertEqual(int(r['sink_edges']),int(r['reads'])*256)
                self.assertAlmostEqual(float(r['total_mW']),sum(float(r[x]) for x in
                    ('internal_mW','switch_mW','leak_mW')),places=5)
                energy=(float(r['total_mW'])-float(quiet['total_mW']))*6*int(r['cycles'])
                self.assertAlmostEqual(energy,int(r['operations'])*float(r['increment_pJ']),places=6)
                if int(r['reads']):
                    self.assertEqual(int(r['operations']),864)
                    self.assertLess(abs(int(r['rising_Q'])/(864*128)-.25),.01)

    def test_finite(self):
        runs=table('finite.csv')
        self.assertEqual(len(runs),10)
        self.assertGreater(max(int(r['trios']) for r in runs),8191)
        for m,g in [('8','8'),('14','14')]:
            run=[r for r in runs if r['model_B']==m]
            target,=[r for r in table('../route/passes.csv') if
                (r['model_B'],r['groups'],r['period'],r['positions'])==(m,g,'196','1')]
            for field,goal in [('read_words','reads'),('fill_words','fill_writes')]:
                events=sum(int(r[field])*(1 if r['projection']=='head' else
                           32 if m=='8' else 48) for r in run)
                self.assertEqual(events*int(g),int(target[goal]))

    def test_timing(self):
        good=[r for r in table('driven_timing.csv') if r['case']=='base']
        self.assertEqual(len(good),9)
        for r in good:
            self.assertEqual(r['sta_pass'],'1')
            self.assertGreaterEqual(float(r['x_early_ns']),.1)
            self.assertLessEqual(float(r['x_late_ns']),3.9)
            self.assertLessEqual(float(r['x_slew_ns']),.5)
        failed=[r for r in table('pins.csv') if r['pass_screen']=='0']
        self.assertEqual(len(failed),1)
        self.assertEqual((failed[0]['build'],failed[0]['banks'],failed[0]['corner'],
                          failed[0]['pin']),('plain','2','ss','ceb'))


if __name__=='__main__':
    unittest.main()
