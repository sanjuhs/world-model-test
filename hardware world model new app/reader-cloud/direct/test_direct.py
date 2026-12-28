"""Validate accounting independently at the 10-token/s comparison point."""
import unittest
import numpy as np
from estimate import HERE,ETA,player,price,controller,rows,sweep,stress

class Direct(unittest.TestCase):
    def test_packet_sizes(self):
        for r in rows(HERE/'route/passes.csv'):
            if r['positions']!='1':continue
            m,g,p=[int(r[k]) for k in ('model_B','groups','period')]
            d=player(m,g,p)
            frames=int(r['padded_weights'])//4096
            self.assertAlmostEqual(d['stored_Gbit'],frames*(136*128+128+8)/1e9)
            self.assertAlmostEqual(d['raw_Gbit'],frames*138*128/1e9)
            self.assertTrue(d['guard24'])
            self.assertGreaterEqual(d['banks']*16384,frames*2193)
            self.assertLess((d['banks']-g)*16384,frames*2193)
            self.assertEqual(int(r['reads'])*128*3,int(r['padded_weights']))

    def test_slack_and_energy(self):
        for m,g,p in ((8,12,196),(14,20,196)):
            t,pace,bg,fees=player(m,g,p,trace=True)
            self.assertTrue((pace==100).all())
            serial=player(m,g,p,overlap=False)
            self.assertEqual(serial['deadline_hits'],512)
            d=player(m,g,p)
            self.assertAlmostEqual(d['worst_ms']+min(1000*(2*(32 if m==8 else 48)*1024*2560*2e-9)/(4*g),
                                                  d['attention_ms']),serial['worst_ms'])
            self.assertAlmostEqual(d['input_W'],(sum(bg.values())+sum(fees.values()).mean()*.01)/ETA)
            self.assertAlmostEqual(d['input_W'],serial['input_W'])
            self.assertAlmostEqual(player(m,g,p,rom=d['max_ROM_pJ'])['input_W'],1)
        self.assertAlmostEqual(player(8,12,196)['input_W'],.89805613,6)
        self.assertEqual(player(8,10,196)['deadline_hits'],210)
        self.assertLess(player(8,8,196)['fast_tps'],8)
        self.assertGreater(player(8,12,196,start=4096)['input_W'],1)
        self.assertGreater(player(8,12,196,phase=6)['input_W'],1)
        self.assertGreater(player(14,20,196)['input_W'],1)

    def test_units(self):
        for k in ('random','quantized'):
            for period in (150,160):
                for a,b,c in zip(price(k,138),price(k,period),price(k,196),strict=True):
                    self.assertEqual(a[0],b[0])
                    self.assertAlmostEqual(b[1],((196-period)*a[1]+(period-138)*c[1])/58)
                    self.assertLess(abs(a[1]/c[1]-1),.015)
        for i in (1,2,4):
            idle,rd,wr,q=controller(i)
            self.assertTrue(.18<idle<.21 and 17<rd<19 and 0<wr<.3 and 31<q<33)

    def test_reproducible(self):
        for label,generator,num in [('systems',sweep,960),('stress',stress,88)]:
            table=rows(HERE/(label+'.csv'))
            self.assertEqual(len(table),num)
            for r,z in zip(table,generator(),strict=True):
                self.assertEqual(set(z),set(r))
                for k,v in z.items():
                    if isinstance(v,str):self.assertEqual(r[k],v)
                    else:self.assertAlmostEqual(float(r[k]),v,delta=max(1e-9,abs(v)*1e-9))
                self.assertAlmostEqual(sum(v for k,v in z.items() if k.endswith('_mW'))/1000,z['input_W'])
                self.assertAlmostEqual(z['paced_tps']*z['mJ_token']/1000,z['input_W'])
                self.assertLessEqual(z['paced_tps'],10.)
                self.assertEqual(z['all_10_under1'],int(z['deadline_hits']==512 and z['input_W']<1))
if __name__=='__main__':unittest.main()
