"""Independent unit checks on budgets, clock duty, rate limits and expert union."""
import math, unittest
from system import rows,forecast,matrix,workload
from split import trial,distribution,templates,sensitivity,replay
from boundary import case,envelope

class Accounting(unittest.TestCase):
    def test_generators(self):
        for file,gen in [('system',matrix),('split',templates),('speculation',sensitivity),('routing',replay),('boundary',envelope)]:
            for a,b in zip(rows(file+'.csv'),gen(),strict=True):
                self.assertEqual(a.keys(),b.keys())
                for key,y in b.items():
                    if isinstance(y,str): self.assertEqual(a[key],y)
                    else: self.assertTrue(math.isclose(float(a[key]),y,rel_tol=1e-9,abs_tol=1e-12),key)

    def test_units(self):
        self.assertEqual(workload(8,2048)[0]*1e9,268566528)
        for model,gb,bps in [(8,4.25,5100),(14,7.4375,8925)]:
            r=forecast(model,150)
            self.assertEqual(r['body_Gbps'],bps)
            self.assertEqual(r['banks'],math.ceil(gb*1e9*137/136/16384))
            self.assertAlmostEqual(r['ROM_read_W'],bps*.3/1000*137/136)
            self.assertAlmostEqual(trial(model,'dense',150)['storage_GB'],gb*137/136)

    def test_system_identity(self):
        for r in matrix():
            self.assertGreaterEqual(r['scheduled_tps'],r['tps'])
            self.assertLess(r['duty'],.85)
            self.assertFalse(r['full_timing_closed'])
            self.assertAlmostEqual(r['input_W']*.9,sum(v for k,v in r.items()
                                        if k.endswith('_W') and k not in ['rails_W','input_W']))

    def test_fixed_vs_sized(self):
        self.assertGreater(forecast(8,10,fit=False)['input_W'],1)
        self.assertLess(forecast(8,10)['input_W'],1)
        self.assertGreater(forecast(8,10,fit=False)['scaled_MAC_W'],forecast(8,10)['scaled_MAC_W'])
        self.assertLess(forecast(8,150)['max_ROM_pJ_bit'],0)

    def test_split_budget(self):
        for r in templates():
            self.assertEqual(r['feasible_rate'],int(r['scheduled_tps']>=r['tps']))
            self.assertEqual(r['meets_both_if_assumed'],int(r['feasible_rate'] and r['input_W']<=1))
            self.assertAlmostEqual(r['input_W']*.9,sum(v for k,v in r.items()
                                      if k.endswith('_W') and k not in ['remaining_rail_W','input_W']))
            self.assertAlmostEqual(r['physical_Gbps'],r['body_Gbps']*138/136)
            if r['feasible_rate']: self.assertLessEqual(r['physical_Gbps'],r['groups']*64*.85+1e-4)

    def test_experts(self):
        for m,n in [(8,5),(14,9)]:
            independent=trial(m,'top1',150,k=2,p=.7)
            self.assertAlmostEqual(independent['emitted_per_pass'],2.19)
            self.assertAlmostEqual(independent['union_B'],.5+1.5*n*(1-(1-1/n)**3))
            self.assertAlmostEqual(trial(m,'top1',150,k=2,p=.7,rho=1)['union_B'],2)
            self.assertAlmostEqual(independent['MAC_G_per_s'],6*150/2.19)
        self.assertLess(max(abs(float(r['rel_error'])) for r in rows('routing.csv')),.02)

    def test_threshold(self):
        r=case()
        self.assertAlmostEqual(r['required_W_at_150'],trial(8,'dense',150,k=2,p=.85)['input_W'])
        cut=r['min_equal_acceptance']
        self.assertEqual(case(accept=cut-1e-5)['meets'],0)
        self.assertEqual(case(accept=cut+1e-5)['meets'],1)
        self.assertFalse(case(p2=.65)['meets'])
        self.assertFalse(case(cache_share=False)['meets'])
        self.assertFalse(case(draft_ms=1)['meets'])

    def test_header_and_phase(self):
        self.assertEqual(len(rows('rom/headers.csv')),60)
        self.assertEqual(sum(int(r['pass_screen']) for r in rows('rom/power_delivery.csv')),46)
        self.assertEqual(len(rows('phase/results.csv')),100)
        for r in rows('phase/results.csv'):
            if float(r['V']) not in [1.2,1.08]: self.assertFalse(int(r['within_20ps']))

if __name__=='__main__':
    unittest.main()
