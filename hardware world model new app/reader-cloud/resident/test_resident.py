"""Offline checks against integrated input watts and the original individual replies."""
import unittest
from resident import B,D,REMOVED,NEED,COUNT,results,replay,target,np

class Resident(unittest.TestCase):
    def test_outputs(self):
        for name,records in results().items():
            archived=B.rows(D/(name+'.csv'))
            self.assertEqual(len(archived),{'budget':36,'deadline':72,'load':180}[name])
            for r,a in zip(records,archived,strict=True):
                self.assertEqual(a.keys(),r.keys())
                for k,v in r.items():
                    if v is None:self.assertEqual(a[k],'')
                    elif isinstance(v,str):self.assertEqual(a[k],v)
                    else:self.assertAlmostEqual(float(a[k]),v,delta=max(abs(v)*1e-9,1e-9))

    def test_subtraction_and_units(self):
        for r in B.rows(D/'budget.csv'):
            key={k:r[k] for k in ('model_B','groups','period','mode')}
            ref=B.pick(D.parent/'integration/balance.csv',stimulus='encoded',**key)
            charge=sum(float(ref[k+'_mW']) for k in REMOVED)*.001
            free=float(ref['input_W'])-charge
            self.assertAlmostEqual(free,float(r['free_store_input_W']),places=8)
            self.assertAlmostEqual(float(r['mean_tps']),float(ref['tps']),places=7)
            self.assertAlmostEqual(float(r['mean_GBs']),float(ref['read_Tbps'])*125,places=6)
            self.assertAlmostEqual(float(r['peak_issue_GBs']),int(key['groups'])*8)
            self.assertLessEqual(float(r['mean_GBs']),float(r['train_GBs']))
            self.assertLessEqual(float(r['train_GBs']),float(r['peak_issue_GBs']))
            self.assertAlmostEqual(free+float(r['max_pJ_bit'])*float(ref['read_Tbps'])/.9,1,places=8)

    def test_deadlines_and_load(self):
        for r in B.cases():
            for mode in ('quantized','random'):
                t,e,k,bits,shape=replay(r,mode)
                for j in (0,.1,.5):
                    allowed=.9*(t-1000*j)-k
                    for rate in (100,150):
                        d=target(t,allowed,bits,rate)
                        timely=512000/t>=rate
                        joint=lambda x:int(np.sum(timely & (((k+bits*x)/.9+1000*j)<t)))
                        self.assertEqual(d['joint_free'],joint(0))
                        self.assertEqual(d['joint_050'],joint(.05))
                        cap=d['joint_99_limit_pJ_bit']
                        if cap is None:
                            self.assertLess(joint(0),NEED)
                        else:
                            self.assertGreaterEqual(joint(cap-1e-10),NEED)
                            self.assertLess(joint(cap+1e-10),NEED)
                        if int(r['model_B'])==14:
                            self.assertEqual(joint(0),0)
        self.assertEqual(NEED,int(np.ceil(.99*COUNT)))

if __name__=='__main__':
    unittest.main()
