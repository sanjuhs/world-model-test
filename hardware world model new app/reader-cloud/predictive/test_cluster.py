import unittest
from cluster import HERE,scalar,pick,inputs,estimate,price,unit_table,sweep
from system import rows

class Predictive(unittest.TestCase):
    def test_physical(self):
        archive=rows(HERE/'power.csv')
        self.assertEqual(len(archive),294)
        for r in archive:
            q=pick(HERE/'power.csv',**{key:r[key] for key in ['top','build','load_fF','corner','method']},mode='quiet')
            self.assertEqual(q['pins'],r['pins'])
            self.assertGreater(int(r['pins']),4000)
            self.assertAlmostEqual(sum(scalar(r,k) for k in ('switching_mW','internal_mW','leakage_mW')),scalar(r),delta=.000005)
            t=scalar(r,'duration_ns')
            if r['mode']=='quiet':continue
            macs=8192 if r['top'] in ('fold','stream') else 4*36864
            self.assertAlmostEqual((scalar(r)-scalar(q))*t/macs,scalar(r,'increment_pJ_MAC'),9)
            self.assertEqual(int(r['match']),int(r['top']!='packer'))
        self.assertTrue(any(r['STA']=='0' for r in archive))
        for x in rows(HERE/'pulse.csv'):
            self.assertTrue(0<float(x['delta_uW'])<.05)

    def test_units(self):
        self.assertEqual(len(rows(HERE/'load_check.csv')),21)
        for r in rows(HERE/'load_check.csv'):
            expected=.5*int(r['weighted_toggles'])*(int(r['hi_fF'])-int(r['lo_fF']))*float(r['volts'])**2/float(r['duration_ns'])
            self.assertAlmostEqual(expected,float(r['predicted_uW']),6)
            self.assertLess(abs(float(r['delta_uW'])-expected),.001)
        for r in unit_table():
            def running(top):
                def fetch(tag):
                    return scalar(inputs(top,tag,r['profile'],r['corner']))
                active=fetch('random' if top=='packer' else r['mode'])
                if top in ('bridge','packer'):return active
                return fetch('quiet')+(active-fetch('quiet'))*137/196
            total=9*(running('stream')+running('fold'))+running('bridge')+running('packer')
            self.assertAlmostEqual(total,r['group_mW_196'],7)

    def test_accounting(self):
        for name,gen,count in [('cluster',unit_table,12),('player',sweep,312)]:
            data=rows(HERE/(name+'.csv'))
            self.assertEqual(len(data),count)
            for item,r in zip(gen(),data,strict=True):
                self.assertEqual(set(r),set(item))
                for k,v in item.items():
                    if isinstance(v,str):self.assertEqual(v,r[k])
                    else:self.assertAlmostEqual(float(r[k]),v,delta=max(abs(v)*1e-9,1e-9))
                if name=='player':
                    self.assertAlmostEqual(item['prior_W']-item['replaced_W'],item['other_W'])
                    self.assertAlmostEqual(item['other_W']+item['dynamic_W']+item['idle_W'],item['input_W'])
                    self.assertAlmostEqual(item['input_W']*1000,item['mJ_token']*item['tps'])
                    self.assertEqual(item['both150'],0)
        self.assertGreater(estimate(8,48,'quantized')['input_W'],1.)
        self.assertAlmostEqual(estimate(8,48,'random')['input_W'],1.04671,4)
        self.assertLess(estimate(8,72,'random',front='random')['input_W'],2.11)
if __name__=='__main__':unittest.main()
