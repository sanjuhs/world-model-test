"""Offline tests of the four device decks and every capture re-evaluation."""
import unittest
import hashlib
from fast import D,read,only,a,prepare,bounds
from screen import table,joint

class FastTests(unittest.TestCase):
    def test_bounds(self):
        g=only(D.parents[1]/'gear/timing.csv',corner='ff',build='g15',load_fF=5)
        self.assertEqual(g['timing_ok'],'1')
        for r,f in zip(read(D/'launch.csv'),bounds(),strict=True):
            self.assertEqual(int(r['lo']),f['lo'])
            self.assertLessEqual(float(r['lo']),f['first_ps'])
            self.assertGreaterEqual(float(r['hi']),f['last_ps'])
            self.assertGreaterEqual(float(r['s']),f['slew_max_ps'])
        rows=read(D.parents[2]/'predictive/reader/guard.csv',build='both',corner='FF',
                  earliest_ps=270,latest_ps=500,load_fF=30)
        self.assertEqual(len(rows),5)
        self.assertTrue(all(r['passed']=='1' for r in rows))

    def test_waveforms(self):
        hashes=set()
        for sample in (475,385):
            for mode in ('random','quantized'):
                rows=read(D/f'{mode}_{sample}.csv')
                c,bits,deck,drivers=prepare(mode,sample)
                digest=hashlib.sha256(deck.encode()).hexdigest()
                hashes.add(digest)
                self.assertEqual(len(drivers),128)
                self.assertEqual(c.lanes,32)
                self.assertEqual(bits.size,512)
                self.assertEqual(len(rows),9)
                for r in rows:
                    self.assertEqual(r['sha256'],digest)
                    self.assertLess(float(r['max_input_fF']),5)
                    self.assertEqual(float(r['total_fJ']),float(rows[0]['total_fJ']))
                    self.assertAlmostEqual(float(r['total_fJ']),sum(float(r[k+'_fJ']) for k in a.RAILS+('rx_lo',)),delta=1e-6)
                    for k in ('first_ps','last_ps'):
                        self.assertAlmostEqual(float(r[k]),float(rows[0][k])+400-int(r['capture_ps']),delta=1e-5)
                    active=(int(r['pass_screen'])==1 and float(r['margin_mV'])>=25 and
                            int(r['transition_errors'])==0 and float(r['first_ps'])>=270 and
                            float(r['slew_min_ps'])>=5)
                    self.assertEqual(int(r['wide_ok']),int(active and float(r['last_ps'])<=500 and float(r['slew_max_ps'])<=100))
                    self.assertEqual(int(r['nominal_ok']),int(active and float(r['last_ps'])<=430 and float(r['slew_max_ps'])<=50))
        self.assertEqual(len(hashes),4)

    def test_rebuild(self):
        rows=read(D/'screen.csv')
        self.assertEqual(len(rows),18)
        self.assertEqual(only(D/'screen.csv',sample_ps=475,capture_ps=400)['wide_ok'],'0')
        self.assertEqual(only(D/'screen.csv',sample_ps=475,capture_ps=340)['nominal_ok'],'1')
        for x,y in zip(joint(),read(D/'joint.csv'),strict=True):
            self.assertEqual(x['center_ps'],int(y['center_ps']))
            self.assertGreater(min(x['early_reserve_ps'],x['late_reserve_ps']),10)
            self.assertLess(abs(x['early_reserve_ps']-x['late_reserve_ps']),1)
        for r,v in zip(rows,table(),strict=True):
            for k,x in v.items():
                if x is None:
                    self.assertEqual(r[k],'')
                else:
                    self.assertAlmostEqual(float(r[k]),x,delta=1e-6)

if __name__=='__main__':
    unittest.main()
