"""Independent time and energy checks for the pending proposal."""
import math
import unittest
from challenge import stress
from system import rows
from draft import sweep

class Draft(unittest.TestCase):
    def test_correction_count(self):
        for p,q in [(0,1),(1,0),(1,1)]:
            for length in (1,2,3,4,31):
                for mode in ('omitted','serial','fused'):
                    t,e,n,c=stress(length=length,p=p,p2=q,trials=1,return_counts=True,
                                   draft_sync=mode)
                    self.assertEqual(n[0],math.ceil(length/(1+p+p*q)))
                    self.assertEqual(c[0],(n[0]-1)*p*q)
        with self.assertRaises(ValueError):
            stress(draft_sync='invalid')

    def test_next_step(self):
        # Two target passes. After first accepts both, the pending token
        # needs 2,051 KV positions, including its own. Reference in SI units.
        def run(mode):
            t,e,n,c=stress(length=4,p=1,p2=1,g=48,trials=1,return_counts=True,
                           draft_sync=mode)
            self.assertEqual((n[0],c[0]),(2,1))
            return t[0]*1e-3,e[0]*1e-3
        old,serial,fused=[run(x) for x in ('omitted','serial','fused')]
        mac=100e6+2*8*768*2051
        bits=100e6*4.25+2*8*256*16*2051
        extra=20e-6+max(mac/512e9,bits/(128e9*8))
        common=.1+34.25/8*5/1024+48*.0016
        self.assertAlmostEqual(serial[0]-old[0],extra,places=12)
        self.assertAlmostEqual(serial[1]-old[1],(20e-6+mac*.2e-12+bits*.5e-12+common*extra)/.9,places=12)
        self.assertEqual(old[0],fused[0])
        self.assertAlmostEqual(fused[1]-old[1],mac*.2e-12/.9,places=12)

    def test_sweep(self):
        for a,b in zip(rows('draft.csv'),sweep(),strict=True):
            for k,v in b.items():
                if isinstance(v,str):
                    self.assertEqual(v,a[k])
                else:
                    self.assertTrue(math.isclose(float(a[k]),v,rel_tol=1e-9,abs_tol=1e-10),k)
            self.assertGreaterEqual(b['draft_forwards'],b['draft_weight_passes'])
            self.assertLess(b['nonfinal_pairs'],b['passes'])
            self.assertAlmostEqual(b['aggregate_tps']*b['mJ_token'],1000*b['input_W'])

if __name__=='__main__':
    unittest.main()
