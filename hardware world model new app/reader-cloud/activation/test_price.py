import math
import unittest
from price import geometry,sweep
from system import rows,pick

class LocalDelivery(unittest.TestCase):
    def test_read_port(self):
        a=geometry(8,48)
        self.assertEqual(a['player_B'],48*14336*3)
        self.assertAlmostEqual(a['fill_Gbit'],48*(32*(3*4096+14336)+4096)*24/1e9)
        self.assertEqual(a['peak_read_GBs_group'],96/8/6)
        for m,g in [(8,48),(8,52),(8,64),(14,96)]:
            q=geometry(m,g)
            self.assertAlmostEqual(q['port_Gbit'],q['padded_B']*3*8/8)
            self.assertAlmostEqual(q['grouped_Gbit'],q['trios']*g*8*16*96/1e9)
            self.assertGreaterEqual(q['padded_B'],m)
            self.assertLess(q['padded_B'],1.02*m)

    def test_traffic(self):
        observed=rows('activation/results.csv')
        self.assertEqual(len(observed),12)
        for traffic,cycles in [('random',1644),('quantized',1644),('mixed',1652),('escapes',3180)]:
            for phase in range(3):
                r=pick('activation/results.csv',traffic=traffic,phase=phase)
                self.assertEqual(r['status'],'OK')
                self.assertEqual(int(r['wire_cycles']),cycles)
                self.assertEqual(int(r['reads_96b']),4*8*16)
                self.assertEqual(int(r['results']),4*64*9)
                self.assertGreater(int(r['conflict_cycles']),0)
                self.assertGreater(int(r['wrong_unbuffered_vectors']),0)

    def test_limit(self):
        def get(r,w,mode='shared'):
            return pick('activation/price.csv',groups=48,sync='serial',delivery=mode,
                        read_pJ=r,write_pJ=w)
        base=pick('gate.csv',groups=48,traffic='random',sync='serial',rom_pJ=.07,
                  policy='goal_aligned')
        self.assertAlmostEqual(float(get(0,0)['input_W']),float(base['input_W']))
        passed=get(.15,.1)
        self.assertEqual(passed['joint100'],'4072')
        self.assertEqual(get(.15,.1,'independent')['joint100'],'0')
        self.assertEqual(get(.3,.1)['input_W'],get(.1,.1,'independent')['input_W'])
        passes_sec=float(base['passes_mean'])*float(base['aggregate_tps'])/512
        watts=passes_sec*(float(passed['ceiling_read_pJ'])-.15)*8042250240e-12/.9
        self.assertAlmostEqual(float(passed['input_W'])+watts,1.)

    def test_sweep(self):
        exported=rows('activation/price.csv')
        self.assertEqual(len(exported),192)
        for r,values in zip(exported,sweep(),strict=True):
            self.assertEqual(r.keys(),values.keys())
            for k,v in values.items():
                if isinstance(v,str): self.assertEqual(r[k],v)
                else: self.assertTrue(math.isclose(float(r[k]),v,abs_tol=1e-10,rel_tol=1e-9),k)

if __name__=='__main__':
    unittest.main()
