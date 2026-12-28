"""Check clock deck identity, convergence and projected duty/energy."""
import hashlib
import math
from pathlib import Path
import sys
import unittest

import gate
from system import rows, pick
sys.path.insert(0,str(Path(__file__).resolve().parent/'phase'))
import restart

class GateTests(unittest.TestCase):
    def test_restart(self):
        saved=rows('phase/restart.csv')
        self.assertEqual(len(saved),52)
        for x,case in zip(saved,restart.cases(),strict=True):
            digest=hashlib.sha256(restart.netlist(*case).encode()).hexdigest()
            self.assertEqual(digest,x['deck_sha256'])
            corner,step,offset,ns=case
            self.assertEqual(x['corner'],corner)
            self.assertEqual(float(x['step_ps']),step)
            self.assertEqual(int(x['offset_pct']),offset)
            self.assertEqual(int(x['recovery_ns']),ns)
            self.assertEqual(int(x['checked_intervals']),11)
            if ns==0 and offset:
                self.assertEqual(int(x['skip_cycles']),-1)
                self.assertGreater(float(x['last_spacing_error_ps']),20)
            elif ns==8:
                self.assertIn(int(x['skip_cycles']),[1,2,3])
            elif ns==2:
                self.assertEqual(int(x['skip_cycles']),int(corner=='ss' and abs(offset)==2))
            else:
                self.assertEqual(int(x['skip_cycles']),0)
                self.assertLess(abs(float(x['restart_net_pJ'])),1e-4)
                self.assertLess(float(x['stopped_uW']),.1)
            if step==3:
                b=pick('phase/restart.csv',corner=corner,step_ps=1.5,offset_pct=offset,recovery_ns=ns)
                self.assertEqual(b['skip_cycles'],x['skip_cycles'])
                for k in ['worst_shift_ps','worst_spacing_ps']:
                    self.assertLess(abs(float(b[k])-float(x[k])),.06)

    def test_physical_units(self):
        s=gate.schedule(8,48)
        self.assertEqual(s['trios'],13635)
        self.assertAlmostEqual(s['raw_ms'],34.5e9/(48*32*2e9)*1e3)
        self.assertAlmostEqual(s['weight_ms'],24e9/(48*3*4096*500e6*.7/137)*1e3)
        self.assertAlmostEqual(s['early_burst_MB_group'],15.092761557)
        # Number of written bits, including padding, from triplets of frames.
        self.assertAlmostEqual(s['padded_B']*1e9*4.25,s['trios']*48*3*136*128)
        self.assertGreater(s['early_burst_MB_group']*1e6,6*16)

    def test_cost(self):
        for m,g in [(8,48),(8,52),(8,64),(14,96)]:
            for traffic in ('quantized','random'):
                data={(r['policy'],r['wake_ns']):r for r in gate.evaluate(m,g,traffic)
                      if r['rom_pJ']==gate.REFERENCE_ROM}
                ref=pick('margins.csv',model_B=m,groups=g,p=.85,target_tps=100,
                         scenario=f'front_{traffic}_0.6')
                self.assertAlmostEqual(data['ungated',0]['input_W'],float(ref['input_W']))
                raw,issue=data['raw_floor',0],data['issue_floor',0]
                self.assertGreater(raw['input_W'],1.)
                self.assertLess(raw['input_W'],issue['input_W'])
                self.assertGreater(issue['gated_fraction'],data['stop',8]['gated_fraction'])
                a,b=data['local',8],data['stop',8]
                self.assertEqual(a['aggregate_tps'],b['aggregate_tps'])
                self.assertEqual(b['wakes_pass'],b['layers']+1)
                self.assertAlmostEqual(a['input_W']-b['input_W'],
                    (a['parked_mW']-b['parked_mW'])*g*.001*b['gated_fraction']/.9)
                self.assertGreater(data['stop',100000]['mJ_token'],b['mJ_token'])
                self.assertLess(data['stop',100000]['aggregate_tps'],b['aggregate_tps'])

    def test_archive(self):
        for a,b in zip(rows('gate.csv'),gate.sweep(),strict=True):
            self.assertEqual(a.keys(),b.keys())
            self.assertAlmostEqual(b['mJ_token']*b['aggregate_tps'],1000*b['input_W'])
            for k,v in b.items():
                if isinstance(v,str):
                    self.assertEqual(a[k],v)
                else:
                    self.assertTrue(math.isclose(float(a[k]),v,rel_tol=1e-9,abs_tol=1e-11),k)

if __name__=='__main__':
    unittest.main()
