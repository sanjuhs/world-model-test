import math
from pathlib import Path
import unittest
from collect import HERE,budget
from system import rows,pick

class Physical(unittest.TestCase):
    def test_power(self):
        traces=rows(HERE/'power.csv')
        self.assertEqual(len(traces),72)
        for row in traces:
            key={k:row[k] for k in ('build','corner','load_fF')}
            idle=pick(HERE/'power.csv',pattern='quiet',**key)
            self.assertAlmostEqual(sum(float(row[k]) for k in ('internal_mW','leak_mW','switch_mW')),
                                   float(row['total_mW']),places=5)
            self.assertEqual(row['pins'],'2653' if row['build']=='repaired' else '2579')
            if row['pattern']=='quiet':
                self.assertEqual(row['incremental_pJ_read_bit'],'')
                continue
            increment=float(row['total_mW'])-float(idle['total_mW'])
            self.assertEqual(int(row['cycles']),548)
            self.assertEqual(int(row['reads']),512)
            self.assertAlmostEqual(increment*1e-3*3288e-9*1e12/(96*512),
                                   float(row['incremental_pJ_read_bit']))

    def test_interface(self):
        checks=rows(HERE/'timing.csv')
        self.assertEqual(len(checks),30)
        for corner in ('tt','ss','ff'):
            for load in (2,5,8,15):
                r=pick(HERE/'timing.csv',build='repaired',load_fF=load,corner=corner,data_latest_ns=.5)
                self.assertEqual(int(r['screen']),int(load!=15 or corner!='ss'))
                if int(r['screen']):
                    self.assertGreaterEqual(float(r['x_early_ns']),.10)
                    self.assertLessEqual(float(r['x_late_ns']),1.45)
                    self.assertLessEqual(float(r['max_path_slew_ns']),.20)
                    self.assertLessEqual(float(r['take_to_request_arrival_ns']),5.20)
        a=pick(HERE/'timing.csv',build='initial',corner='ss',load_fF=8,data_latest_ns=.5)
        self.assertLess(float(a['setup_ns']),-.39)
        self.assertEqual((HERE/'slow.log').read_text().count('(VIOLATED)'),60)
        window=rows(HERE/'engine/window.csv')
        self.assertEqual(len(window),18)
        self.assertEqual(sum(float(r['x_hold_ns'])<0 for r in window),3)
        for row in window:
            self.assertLess(float(row['take_max_ns']),3.50)
            self.assertGreater(float(row['take_min_ns']),.10)
            if float(row['x_min_ns'])==.1:
                self.assertGreater(min(float(row[k]) for k in ('setup_ns','hold_ns','x_hold_ns')),0)

    def test_allowance(self):
        source=[dict(r,load_fF=int(r['load_fF']),total_mW=float(r['total_mW']),
                     incremental_pJ_read_bit=float(r['incremental_pJ_read_bit'] or 0))
                for r in rows(HERE/'power.csv')]
        for a,b in zip(rows(HERE/'budget.csv'),budget(source),strict=True):
            for k,v in b.items():
                self.assertTrue(math.isclose(float(a[k]),v,rel_tol=1e-8,abs_tol=1e-9),k)
            self.assertAlmostEqual(b['input_without_RAM_read_W']+
                    b['read_Gbps']*b['max_RAM_pJ_read_bit']*.001/.9,1.)
            if b['load_fF']==8:
                self.assertEqual(b['input_with_0p15pJ_RAM_W']<1,b['groups']==48)

if __name__=='__main__':
    unittest.main()
