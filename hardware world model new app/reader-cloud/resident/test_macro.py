"""Capacity, leakage and per-access energy of the SRAM substitution."""
import unittest
from macro import B,D,screen

class Macro(unittest.TestCase):
    def test_archive_and_units(self):
        saved=B.rows(D/'macro.csv')
        self.assertEqual(len(saved),96)
        for r,v in zip(saved,screen(),strict=True):
            for k,x in v.items():
                if isinstance(x,str):self.assertEqual(x,r[k])
                else:self.assertAlmostEqual(float(r[k]),x,delta=max(1,abs(x))*1e-9)
            spec=B.pick(B.RAM/'views.csv',corner=r['corner'],macro=r['macro'])
            width=int(r['macro'].split('x')[1])
            count=v['copies']
            self.assertEqual(v['capacity_B'],4096*count)
            self.assertLessEqual(v['read_B'],v['capacity_B'])
            self.assertLess(v['capacity_B']-v['read_B'],v['issue_banks']*4096)
            self.assertEqual(count%v['issue_banks'],0)
            self.assertGreaterEqual(v['issue_banks']*width/float(spec['read_period_ns']),v['groups']*64)
            self.assertAlmostEqual(1e6*v['standby_W']/count,float(spec['standby_uW']))
            self.assertAlmostEqual(1e3*v['peak_read_W'],float(spec['read_pJ'])*128/width/2*v['groups'])
            if r['corner']=='tt1p2v25cctyp':
                self.assertGreater(v['standby_W'],2)
                if v['groups']==56:self.assertGreater(v['input_read_only_W'],1)

if __name__=='__main__': unittest.main()
