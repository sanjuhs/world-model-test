from pathlib import Path
import unittest
import budget as b
from extract import JOINED
from system import rows, pick

HERE=Path(__file__).resolve().parent

class TestController(unittest.TestCase):
    def test_timings(self):
        self.assertEqual(len(rows(HERE/'timing.csv')),60)
        self.assertEqual(len(rows(HERE/'corner.csv')),54)
        self.assertEqual(len(rows(HERE/'limits/limits.csv')),144)
        self.assertEqual(len(rows(HERE/'limits/engine.csv'))+len(rows(HERE/'limits/wide.csv')),42)
        for c,mem,limit in [('tt',b.TT,.246),('ss','ss1p08v125ccmax',.452),('ff','ff1p32vm40ccmin',.187)]:
            m=pick(HERE/'limits/enable.csv',corner=mem)
            self.assertLessEqual(float(m['hold_max_ns']),limit)
            self.assertLess(float(m['setup_max_ns']),1)
            for layout in JOINED:
                trial=[pick(HERE/'corner.csv',corner=c,layout=layout,ceb_fF=f) for f in (9,15,20)]
                if layout in ('raw','icg'):
                    self.assertTrue(all(int(r['pin_violations'])>0 for r in trial))
                    continue
                for r in trial:
                    self.assertEqual(int(r['interface_screen']),1)
                    self.assertGreater(float(r['ceb_early_ns']),limit+.020)
                    self.assertLess(float(r['ceb_late_ns']),6.-1.-.050)
                    self.assertGreater(float(r['data_early_ns']),.10)
                    self.assertLess(float(r['data_late_ns']),3.)
                    self.assertGreater(min(float(r[x]) for x in ('setup_ns','hold_ns')),0)
        self.assertLess(float(pick(HERE/'timing.csv',layout='shift2',corner='ss',ceb_fF=20)['setup_ns']),0)
        self.assertLess(float(pick(HERE/'timing.csv',layout='split16',corner='tt',ceb_fF=20)['hold_ns']),0)

    def test_activity(self):
        self.assertEqual(len(rows(HERE/'power.csv')),78)
        self.assertEqual(len(rows(HERE/'activity.csv')),54)
        for r in rows(HERE/'activity.csv'):
            keys={k:r[k] for k in ('corner','layout','pattern')}
            prior=pick(HERE/'power.csv',**keys)
            edge=pick(HERE/'edges.csv',layout=r['layout'],pattern=r['pattern'])
            self.assertEqual(r['pins'],prior['pins'])
            active=r['pattern']!='quiet'
            self.assertEqual(int(edge['clock_cycles']),548)
            if r['layout']=='flat':
                self.assertAlmostEqual(float(prior['total_mW']),float(r['total_mW']),places=6)
            else:
                self.assertLess(float(r['total_mW']),float(prior['total_mW']))
                self.assertEqual(int(edge['gated_sink_rises']),2*49152 if active else 0)
            self.assertAlmostEqual(sum(float(r[k+'_mW']) for k in ('internal','switching','leakage')),
                                   float(r['total_mW']),places=6)
            if active:
                idle=pick(HERE/'activity.csv',layout=r['layout'],corner=r['corner'],pattern='quiet')
                self.assertAlmostEqual(float(r['incremental_pJ_bit'])*49152/3288,
                                       float(r['total_mW'])-float(idle['total_mW']),places=7)

    def test_replay(self):
        records=rows(HERE/'budget.csv')
        cases=list(b.sweep())
        self.assertEqual(len(records),len(cases))
        self.assertEqual(len(records),324)
        for r,target in zip(records,cases):
            for k,v in target.items():
                if isinstance(v,str):
                    self.assertEqual(v,r[k])
                else:
                    self.assertAlmostEqual(float(r[k]),v,delta=1e-8*max(1,abs(v)),msg=k)
            self.assertAlmostEqual(target['input_W']*1000,sum(target[k+'_mW'] for k in
                                   ('prior','memory','pins','controller')),places=7)
            self.assertAlmostEqual(target['input_W']*1000,target['aggregate_tps']*target['mJ_token'],places=7)

    def test_replace_selector(self):
        for m,g in ((8,48),(8,52),(8,64),(14,96)):
            for layout,packed in (('split16',1),('raw8',0)):
                r=b.evaluate(m,g,layout)
                s=pick(HERE.parent/'service.csv',groups=g,macro='256x128',corner=b.TT,
                       packed=packed,extra_pJ_bit=0)
                self.assertAlmostEqual(float(s['aggregate_tps']),r['aggregate_tps'],places=6)
                _,_,_,n=b.basecase(m,g)
                selector=float(s['selector_fixed_mW'])+float(s['selector_mJ_pass'])*n.mean()*r['aggregate_tps']/512
                self.assertAlmostEqual(float(s['input_W'])*1000-selector/.9,
                                       r['prior_mW']+r['memory_mW'],places=5)
        self.assertLess(b.evaluate(8,48)['input_W'],1)
        self.assertGreater(b.evaluate(8,48,front='quantized')['input_W'],1.3)
        self.assertGreater(b.evaluate(8,72)['aggregate_tps'],150)
        self.assertGreater(b.evaluate(8,72)['input_W'],1.3)


if __name__=='__main__':
    unittest.main()
