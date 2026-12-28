import unittest
from attention import HERE,experiment,rows,sweep,compact,player,service,np

class Independent(unittest.TestCase):
    def test_saved(self):
        for file,count,gen in [('compact',210,compact),('attention',1280,sweep)]:
            recorded=rows(HERE/(file+'.csv'))
            self.assertEqual(len(recorded),count)
            for old,new in zip(recorded,gen(),strict=True):
                self.assertEqual(old.keys(),new.keys())
                for k,v in new.items():
                    if isinstance(v,str):
                        self.assertEqual(old[k],v)
                    else:
                        self.assertAlmostEqual(float(old[k]),v,delta=max(1e-9,abs(v)*1e-9))
                if new['min_util_for_all']!='blocked':
                    self.assertEqual(new['FIFO_hits']==512,new['util']>=new['min_util_for_all'])
                else:
                    self.assertLess(new['FIFO_hits'],512)

    def test_attention_rate(self):
        for g in (9,10,11):
            for p in (163,165,196):
                a=service(8,g,p,False,2048,16,.7)
                # Independent 3 engines x 4,096 MACs per 822 ns, four slots charged.
                work=2*32*4096*2560
                self.assertAlmostEqual(a[4][-1],4*work*822e-6/(.7*3*g*4096))
                np.testing.assert_allclose(a[4],service(8,g,163,True,2048,16,.7)[4])
                self.assertAlmostEqual(a[-1][-1],
                    float(a[0]['pass_ms'])+129*(.002+12e-6)+.05+a[3][-1]+a[4][-1])
        for u in (0,-.5,1.01):
            with self.assertRaises(AssertionError):player(8,10,196,attention_util=u)

    def test_new_boundaries(self):
        for g,s,overlap,linked,low,high in [(10,2048,True,210,213,512),(10,2048,False,0,0,154),
                                             (12,4096,True,140,147,512),(12,2048,False,512,512,512)]:
            x,y,z,w=experiment(8,g,196,s,overlap)
            self.assertEqual((x['FIFO_hits'],y['FIFO_hits'],w['FIFO_hits']),(linked,low,high))
        a=player(8,10,163,overlap=False,attention_util=.70)
        self.assertAlmostEqual(a['worst_ms'],98.497316857,7)
        self.assertEqual(a['all_10_under1'],1)
        self.assertAlmostEqual(a['input_W'],.8621264824,7)
        self.assertEqual(player(8,9,163,attention_util=.7)['deadline_hits'],506)
        self.assertEqual(player(8,11,196,overlap=False,attention_util=.7)['deadline_hits'],395)
        self.assertAlmostEqual(a['input_W'],player(8,10,163,attention_util=1)['input_W'])
        self.assertGreater(player(8,12,196,start=4096,attention_util=1)['input_W'],1)
if __name__=='__main__':unittest.main()
