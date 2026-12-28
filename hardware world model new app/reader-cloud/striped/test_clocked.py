"""Cross-check the on-time of the clock root against actual scheduled cycles."""
import unittest
from budget_strip import HERE,ROOT,pick,rows,scalar,scenario,fast,slow,ETA,ref,replay
from clock_budget import table

class Clock(unittest.TestCase):
    def test_saved(self):
        gold=rows(HERE/'clocked.csv')
        self.assertEqual(len(gold),468)
        for row,x in zip(gold,table(),strict=True):
            for k,v in x.items():
                if isinstance(v,str):self.assertEqual(row[k],v)
                else:self.assertAlmostEqual(float(row[k]),v,delta=max(abs(v)*2e-9,1e-8))
            self.assertGreater(x['input_W'],1)
            self.assertAlmostEqual(x['tps']*x['mJ_token']/1000,x['input_W'])
            self.assertAlmostEqual((x['input_W']-x['before_W'])*1000,
                                   x['clock_mW']+x['local_correction_mW'])
    def test_independent_duty(self):
        for x in table():
            m,g,p=ref(x).values()
            if x['clock']=='always':
                target=1.
            elif x['case']=='single':
                r=pick(HERE/'offset_plans.csv',model_B=m,groups=g,period=p)
                target=(int(r['trios'])*p*6e-9+30e-9)*x['tps']
            else:
                r=scenario(m,g,p)
                d=pick(ROOT/'acceptance/rates.csv',case=x['source'])
                rates=(scalar(d,'p_first'),scalar(d,'p_second_given_first'))
                n,a,b,*_=replay(m,g,rates,9 if x['policy']=='park' else 16,'serial',1)
                secs=512./x['tps']
                if x['clock']=='gaps':target=1.-(a+b).mean()*.001/secs
                else:target=n.mean()*(int(r['trios'])*p*6e-9+30e-9)/secs
            self.assertAlmostEqual(x['duty'],target,8)
            self.assertTrue(0<target<=1.)
            tree=pick(HERE/'clock'/(x['scheme']+'.csv'),tag=x['wiring'],sites=x['grid'])
            watts=(target*(scalar(tree,'switching_mW')+scalar(tree,'internal_mW'))+
                   scalar(tree,'leakage_mW'))*g*.001/ETA
            self.assertAlmostEqual(x['clock_mW']*.001,watts,8)
    def test_peak(self):
        r=pick(HERE/'clocked.csv',case='fast',groups=56,period=138,phase='0.6',mode='random',
               wiring='nominal',clock='always',scheme='choice',source='assumption85')
        self.assertAlmostEqual(scalar(r,'clock_mW'),12.934689385*56/.90)
        self.assertAlmostEqual(scalar(r,'input_W'),3.20512,5)
        self.assertGreater(scalar(r,'local_correction_mW'),77)
        self.assertLess(scalar(r,'local_correction_mW'),79)
if __name__=='__main__':unittest.main()
