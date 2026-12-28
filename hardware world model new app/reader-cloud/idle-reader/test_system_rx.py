import unittest
from system_rx import HERE,sweep,scalar,pick
from system import rows

class IdlePlayer(unittest.TestCase):
    def test_coverage(self):
        archive=rows(HERE/'system.csv')
        self.assertEqual(len(archive),110)
        for r,v in zip(archive,sweep(),strict=True):
            for k,x in v.items():
                if isinstance(x,str):self.assertEqual(x,r[k])
                else:self.assertAlmostEqual(x,float(r[k]),delta=max(abs(x)*1e-9,1e-9))
            self.assertTrue(0<v['issue_fraction']<=v['enabled_fraction']<=1)
            self.assertEqual(v['endpoint_and_latest_screen'],int(v['build']!='hparity16'))
            self.assertAlmostEqual(v['prior_input_W']-v['input_W'],v['saved_mW']*.001)
            if v['build']=='hbase':
                self.assertEqual(v['saved_mW'],0)

    def test_static_does_not_apply_in_sleep(self):
        q=pick(HERE/'system.csv',model_B=8,groups=72,positions=3,mode='random',build='hboth8')
        f=lambda k:float(q[k])
        self.assertAlmostEqual(f('issue_delta_mW'),(4.962381441-5.423376337)*72*f('issue_fraction')/.90,5)
        self.assertAlmostEqual(f('idle_delta_mW'),(.5085763405-2.379990648)*72*(f('enabled_fraction')-f('issue_fraction'))/.9,5)
        self.assertLess(abs(f('sleep_delta_mW')),.001)
        self.assertAlmostEqual(f('saved_mW'),35.31858,4)
if __name__=='__main__':unittest.main()
