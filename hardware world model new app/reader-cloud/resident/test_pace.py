"""Check the 512-token duty cycle, independent unit conversions and joint limits."""
import unittest
import pace
from resident import B,D,NEED,COUNT,replay,np


class Pacing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples=list(pace.generate())
        cls.frontier=pace.best(cls.samples)

    def test_tables(self):
        for name,rows,count in [('pace',self.samples,1152),('best',self.frontier,95)]:
            self.assertEqual(len(rows),count)
            for r,x in zip(rows,B.rows(D/(name+'.csv')),strict=True):
                self.assertEqual(r.keys(),x.keys())
                for k,n in r.items():
                    if n is None:self.assertEqual(x[k],'')
                    elif isinstance(n,str):self.assertEqual(x[k],n)
                    else:self.assertAlmostEqual(float(x[k]),n,delta=1e-9*max(abs(n),1))

    def test_prior(self):
        found=0
        for r in self.samples:
            if (r['source'],r['profile'],r['static_rail_mW'])!=('assumption85','original',0):
                continue
            ref=B.pick(D/'deadline.csv',deadline_tps=r['target'],mode=r['mode'],**B.ref(r))
            self.assertEqual(r['timely'],int(ref['timely']))
            old=ref['joint_99_limit_pJ_bit']
            if old:self.assertAlmostEqual(r['original_99'],float(old))
            else:self.assertIsNone(r['original_99'])
            found+=1
        self.assertEqual(found,72)

    def test_reply_joules(self):
        # Recompute at the input in SI units, with no mJ, ms or Gbit scaling in the ledger.
        for groups,p,target in [(48,163,100),(64,138,150)]:
            case=B.scenario(8,groups,p)
            t,_,player,bits,_=replay(case,'random')
            elapsed=np.maximum(t/1000,512/(target+1))
            for q in pace.assess(case,'assumption85','random','original'):
                if q['target']!=target:continue
                base=(player*.001/.9+(elapsed-t/1000)*q['powered_idle_W']+
                      elapsed*q['static_rail_mW']*.001/.9+q['load_J'])
                for price in [25,50,100,150]:
                    joules=base+bits*1e9*price*1e-15/.9
                    count=np.count_nonzero((joules/elapsed<1)&(512/elapsed>=target))
                    self.assertEqual(q[f'joint_{price}_fJ'],count)
                    self.assertAlmostEqual(q[f'input_W_{price}_fJ'],joules.sum()/elapsed.sum())
                faster=player*.001/.9+t/1000*q['static_rail_mW']*.001/.9+q['load_J']
                self.assertAlmostEqual(q['extra_idle_mJ_token'],(base-faster).mean()*1000/512)
                self.assertAlmostEqual(q['mean_GBs'],bits.sum()/8/elapsed.sum())
                self.assertAlmostEqual(q['paced_tps'],512*COUNT/elapsed.sum())

    def test_thresholds(self):
        for r in self.samples:
            self.assertLessEqual(r['paced_tps'],r['unpaced_tps']+1e-8)
            self.assertLessEqual(r['paced_tps'],r['target']+1+1e-8)
            self.assertLessEqual(r['mean_GBs'],r['peak_GBs'])
            for price in (25,50,100,150):
                passed=(r[f'input_W_{price}_fJ']<1 and r[f'joint_{price}_fJ']>=NEED)
                self.assertEqual(passed,(r['combined_limit_pJ_bit'] or 0)>price*.001)
        for w in self.frontier:
            self.assertGreaterEqual(w['paced_tps'],w['target'])
            self.assertGreaterEqual(w['timely'],NEED)
            self.assertLessEqual(w['wire_use'],w['wire_cap'])
            self.assertEqual(w['model_B'],8)


if __name__=='__main__':
    unittest.main()
