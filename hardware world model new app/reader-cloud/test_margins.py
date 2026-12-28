"""Physical unit, accounting and empirical boundary checks for the sensitivity study."""
import unittest
import math
import numpy as np
from challenge import stress
from system import rows,pick
import margins as m


class Margins(unittest.TestCase):
    def test_profile(self):
        for pattern in ('random','quantized'):
            a=m.profile(pattern)
            self.assertAlmostEqual(a['analog_idle_mW']+64*a['data_pJ'],a['analog_active_mW'])
            self.assertAlmostEqual(a['digital_idle_mW']+64*a['frame_pJ'],a['digital_active_mW'])
        self.assertAlmostEqual(m.REFERENCE_ROM,8.2656/64)

    def test_energy_replacement(self):
        for g in (48,52):
            results={r['scenario']:r for r in m.evaluate(8,g,.85)}
            ref=results['target']
            prev=pick('continuous.csv',model_B=8,p1=.85,target_tps=100,rejection_bursts=1,
                      groups=g,attention_slots=4,utilization=.7)
            self.assertAlmostEqual(ref['input_W'],float(prev['full_input_W']))
            self.assertEqual(ref['joint_pass'],int(prev['unpaced_both']))
            bits=ref['body_Gbps']*1e9*137/136
            self.assertAlmostEqual(ref['input_W']+bits*(ref['mean_max_rom_pJ']-.07)*1e-12/.9,1.)
            self.assertAlmostEqual(ref['input_W']+g*(ref['mean_max_clock_mW']-1)*1e-3/.9,1.)
            added=(8.2656/64-.07)*1e-12*bits/.90
            self.assertAlmostEqual(results['macro_event']['input_W']-ref['input_W'],added)
            self.assertEqual(results['macro_event']['joint_pass'],4085 if g==48 else 0)
            floor=results['analog_idle_inclusive_floor']
            self.assertGreater(floor['input_W'],1.)
            self.assertAlmostEqual(floor['input_if_divider_at_60pct_W']-floor['input_W'],
                                   g*(.3**2/200)*(1/.6-1/.9))
            self.assertAlmostEqual(results['analog_idle_plus_replicas']['input_W']-floor['input_W'],
                                   g*.0006/.9)

    def test_order_statistic(self):
        t,e,n=stress(g=48,p=.85,burst=True,folds=4,util=.7,return_trials=True)
        bound=next(m.evaluate(8,48,.85))['joint99_max_rom_pJ']
        for eps in (-1e-9,1e-9):
            revised=e+n*(34.25*(bound+eps-.07))/.9
            hits=((revised<t)&(t<=5120)).sum()
            self.assertEqual(hits>=math.ceil(.99*len(t)),eps<0)
        self.assertEqual(next(m.evaluate(8,43,.85))['joint99_max_rom_pJ'],'')

    def test_archive(self):
        for r,actual in zip(rows('margins.csv'),m.sweep(),strict=True):
            for key,val in actual.items():
                if isinstance(val,str): self.assertEqual(r[key],val)
                else: self.assertTrue(math.isclose(float(r[key]),val,rel_tol=1e-9,abs_tol=1e-11),key)
            self.assertTrue(0<=actual['busy_slots']<=1)
            self.assertLessEqual(actual['joint_pass'],actual['rate_pass'])

if __name__=='__main__':
    unittest.main()
