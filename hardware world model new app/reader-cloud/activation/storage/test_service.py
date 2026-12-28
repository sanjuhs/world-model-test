import math
import unittest
from service import HERE,sweep
from system import pick,rows

class Service(unittest.TestCase):
    def test_corner_reference(self):
        ref=rows(HERE/'views.csv')
        self.assertEqual(len(ref),24)
        for macro in ('256x128','512x64','1024x32'):
            tt=pick(HERE/'views.csv',macro=macro,corner='tt1p2v25cctyp')
            old=pick('../reader-optimization/buffer/inputs.csv',macro=macro)
            for key in old:
                self.assertEqual(tt[key],old[key])
        self.assertLess(max(float(row[k]) for row in ref for k in
                            ('read_period_ns','write_period_ns','clk_q_ns')),6)

    def test_transactions(self):
        def get(corner='tt1p2v25cctyp',packed=1):
            return pick(HERE/'service.csv',groups=48,extra_pJ_bit=0,macro='256x128',
                        corner=corner,packed=packed)
        packed=get()
        raw=get(packed=0)
        self.assertEqual(int(packed['macros']),48*11)
        self.assertEqual(int(raw['macros']),48*14)
        writes=3*(4096*97+14336*32)//16
        self.assertEqual(int(packed['fill_cycles']),writes)
        self.assertEqual(int(packed['read_cycles']),13635*8*12)
        self.assertAlmostEqual(float(packed['write_mJ_pass']),writes*48*16.2931e-9)
        self.assertAlmostEqual(float(packed['read_mJ_pass']),13635*96*48*12.0293e-9)
        self.assertAlmostEqual(float(packed['added_ms_pass']),6e-6*(writes+129*2)-.040128)
        self.assertAlmostEqual(float(raw['fill_ms'])/float(packed['fill_ms']),4/3)
        self.assertEqual(int(packed['both100']),3956)
        self.assertEqual(int(get('ff1p32v125ccmin')['both100']),0)
        for k in ('mJ_token','input_W','area_mm2'):
            self.assertLess(float(packed[k]),float(raw[k]))

    def test_sum_rails(self):
        b=pick(HERE/'service.csv',groups=48,macro='256x128',corner='tt1p2v25cctyp',
               packed=1,extra_pJ_bit=0)
        a=pick('activation/price.csv',groups=48,sync='serial',read_pJ=0,
               write_pJ=0,delivery='shared')
        passes=float(pick('draft.csv',groups=48,draft_M=100,policy='serial',
                          start=2048,p=.85)['passes'])
        dur=512/float(a['aggregate_tps'])
        extra=passes*float(b['added_ms_pass'])*.001
        base=dur*float(a['input_W'])*.9
        fixed=.1+float(a['padded_B'])*4.25*137/136/8*5/1024+48*.0016
        J=base+fixed*extra+passes*sum(float(b[k])*.001 for k in
            ('read_mJ_pass','write_mJ_pass','selector_mJ_pass'))
        J+=(dur+extra)*(float(b['leakage_mW'])+float(b['selector_fixed_mW']))*.001
        self.assertAlmostEqual(float(b['input_W']),J/(dur+extra)/.9)

    def test_replay_and_export(self):
        results=rows(HERE/'replay.csv')
        self.assertEqual([int(r['underruns']) for r in results],[2,1,0,0,0])
        for r in results:
            self.assertEqual(int(r['fault']),int(int(r['underruns'])!=0))
            self.assertEqual(int(r['verified_words'])*96,int(r['reads'])*128)
        out=rows(HERE/'service.csv')
        self.assertEqual(len(out),256)
        for expected,actual in zip(sweep(),out,strict=True):
            for k,v in expected.items():
                if isinstance(v,str): self.assertEqual(v,actual[k])
                else: self.assertTrue(math.isclose(float(actual[k]),v,rel_tol=1e-8,abs_tol=1e-9),k)
            self.assertAlmostEqual(expected['input_W']*1000,expected['mJ_token']*expected['aggregate_tps'])

if __name__=='__main__':
    unittest.main()
