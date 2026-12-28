"""Recompute source-bit prices and check the synthetic reply ledger."""
from pathlib import Path
import unittest
from player import direct, finite, sweep, TT, engine
from system import pick, rows

HERE=Path(__file__).resolve().parent

class Integrated(unittest.TestCase):
    def test_timing(self):
        t=rows(HERE/'timing.csv')
        self.assertEqual(len(t),60)
        for name,n in [('p8',14),('p16',11),('compact',7),('early',15)]:
            self.assertEqual(sum(int(r['interface_pass']) for r in t if r['build']==name),n)
        for r in t:
            if r['interface_pass']=='1':
                self.assertGreaterEqual(min(float(r[k]) for k in ('setup_ns','hold_ns')),0)
                self.assertLessEqual(float(r['addr_slew_ns']),.4)
                self.assertLessEqual(float(r['ceb_slew_ns']),.4)
                self.assertEqual(r['pin_violations'],'0')
            if r['build']=='early':
                self.assertGreater(float(r['hold_ns']),.06)
            if r['build']=='compact' and r['case']=='base' and r['corner']=='ss':
                self.assertLess(float(r['hold_ns']),-.07)
        for path,placement,cap in [('compact/load','left',56),('controller/loads','two_sides',112)]:
            v=pick(HERE.parent/path/'loads.csv',corner='tt',placement=placement)
            self.assertEqual(round(float(v['total_fF_mean'])),cap)
            self.assertEqual(v['outside_grid'],'0')

    def test_meter(self):
        p=rows(HERE/'power.csv')
        self.assertEqual(len(p),72)
        for r in p:
            quiet=r['pattern']=='quiet'
            self.assertEqual(int(r['sink_edges']),0 if quiet else 98304)
            self.assertEqual(int(r['checked_vectors']),0 if quiet else 7680)
            self.assertEqual(int(r['complete_reads']),0 if quiet else 1920)
            if not quiet:
                idle=pick(HERE/'power.csv',pattern='quiet',build=r['build'],corner=r['corner'])
                delta=(float(r['total_mW'])-float(idle['total_mW']))*.001
                price=delta*548*6e-9/49152*1e12
                self.assertAlmostEqual(price,float(r['incremental_pJ_bit']),places=7)

    def test_ledger(self):
        for table,records,n in [('player.csv',list(sweep()),186),('direct.csv',list(direct()),16)]:
            self.assertEqual(len(records),n)
            for saved,r in zip(rows(HERE/table),records,strict=True):
                for key,v in r.items():
                    if isinstance(v,str):
                        self.assertEqual(v,saved[key])
                    else:
                        self.assertAlmostEqual(v,float(saved[key]),delta=1e-8*max(1,abs(v)))
                if table=='player.csv':
                    self.assertAlmostEqual(r['input_W']*1000,r['aggregate_tps']*r['mJ_token'],places=7)
                    self.assertAlmostEqual(r['input_W']*1000,sum(r[k] for k in
                        ['prior_mW','RAM_mW','control_mW','hop_mW','replacement_mW']),places=7)
                else:
                    self.assertAlmostEqual((r['prior_W']-r['new_input_W'])*.9,r['old_engine_W']-r['engine_W'])
                    gmac=r['model_B']*r['tps']
                    calc=(gmac*float(engine(r['activity'])['increment_pJ_MAC'])+
                          3*r['groups']*float(engine('quiet')['total_mW']))/1000
                    self.assertAlmostEqual(calc,r['engine_W'],places=7)

    def test_failure_and_success(self):
        r=finite(8,48)
        self.assertEqual(r['both100'],3956)
        self.assertLess(r['input_W'],1.)
        self.assertGreater(finite(8,48,price=.5)['input_W'],1.)
        self.assertGreater(finite(8,48,False,cap=112)['input_W'],1.)
        self.assertGreater(finite(8,48,front='random',logic='tap16')['input_W'],3.7)
        self.assertGreater(finite(8,72)['aggregate_tps'],150)
        self.assertLess(finite(8,72)['p05_tps'],150)
        self.assertGreater(finite(8,72)['input_W'],1.3)
        work=pick(HERE.parent/'ownership/budget.csv',model_B=8,groups=48,mode='ring',corner=TT)
        self.assertAlmostEqual(r['hop_mW'],8*float(work['ring_GB_hops_s'])*.2/.90,places=6)

if __name__=='__main__':
    unittest.main()
