"""Recompute additive terms and all per-reply energy deltas."""
import unittest
import numpy as np
from compare import HERE,CASES,new,evaluate,block,pick,rows,sweep
from account import account,ledger,stress,sequences

class Comparison(unittest.TestCase):
    def test_slew(self):
        for kind in ('PAIRWIDE','wide'):
            idle=block(kind,'quiet')
            for activity in ('quantized','random'):
                row=block(kind,activity)
                dyn=float(row['total_mW'])-float(idle['total_mW'])
                self.assertAlmostEqual(dyn*274*6/8192,float(row['increment_pJ_MAC']),8)
        for kind,delay,expected in [('final',1.5,0),('wide',1.5,1),('wide',1.75,0)]:
            r=pick(HERE/'tree/chain.csv',variant=kind,corner='ss',rx_latest_ns=delay)
            self.assertEqual(int(r['passed']),expected)
            self.assertEqual(int(float(r['setup_ns'])>0),expected)

    def test_traces(self):
        for p in (0,.85,1):
            live,extra=sequences(p)
            self.assertTrue(np.all(live[:,0]))
            self.assertFalse(np.any(extra[:,0]))
            self.assertFalse(np.any(extra&~live))
            self.assertTrue(np.array_equal(extra[:,3:],live[:,3:]&live[:,:-3]&~live[:,1:-2]&~live[:,2:-1]))
            if p in (0,1):
                self.assertTrue(np.all(live.sum(axis=1)==(512 if p==0 else 171)))
                self.assertTrue(np.all(extra.sum(axis=1)==(0 if p==0 else 170)))

    def test_reply_reconstruction(self):
        for m,g in CASES:
            for mode in ('quantized','random','goal'):
                for clocks in (('on',) if mode=='goal' else ('on','shared','private')):
                    t,e,n,c=account(m,g,mode,clocks,return_trials=True)
                    if mode=='goal':
                        ref=new(m,g,mode,mode,return_trials=True)
                    else:
                        ref=evaluate(m,g,mode,'wide',clocks,True)
                    for a,b in zip((t,e,n),ref,strict=True):
                        np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
                    self.assertTrue(all(np.all(v>=0) for v in c.values()))

    def test_tables(self):
        for name,it,count in [('comparison',sweep,108),('ledger',ledger,42),('sensitivity',stress,480)]:
            archived=rows(HERE/(name+'.csv'))
            self.assertEqual(len(archived),count)
            for row,actual in zip(archived,it(),strict=True):
                self.assertEqual(set(row),set(actual))
                for key,v in actual.items():
                    if isinstance(v,str):self.assertEqual(row[key],v)
                    else:self.assertAlmostEqual(float(row[key]),v,delta=max(1e-9,abs(v)*1e-9))
                self.assertAlmostEqual(actual['mJ_token']*actual['tps']/1000,actual['input_W'])
                if name=='comparison':
                    self.assertAlmostEqual(actual['active_W']+actual['engine_base_W']+actual['other_W'],actual['input_W'])
                    self.assertAlmostEqual(actual['prior_W']+actual['delta_active_W']+actual['delta_fixed_W'],actual['input_W'])
                    self.assertLess(actual['engine_budget_pJ_MAC'],0)
                    self.assertGreater(actual['other_W'],1.)
                else:
                    self.assertAlmostEqual(sum(v for k,v in actual.items() if k.endswith('_mW'))/1000,actual['input_W'])
                    self.assertAlmostEqual(sum(v for k,v in actual.items() if k.endswith('_ms_per_pass'))*actual['passes']*actual['tps'],512000)
                self.assertEqual(actual['both_150' if name=='comparison' else 'both150'],0)

if __name__=='__main__':unittest.main()
