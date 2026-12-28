import unittest
from balance import (D,ROOT,ROM,PHY,ETA,np,rows,pick,scalar,scenario,
                     entries,sensitivity,integrate,replay,cases)

class Rebuild(unittest.TestCase):
    def test_regenerate(self):
        for file,gen,n in [('balance',entries,72),('sensitivity',sensitivity,243)]:
            archived=rows(D/(file+'.csv'))
            self.assertEqual(len(archived),n)
            for r,d in zip(archived,gen(),strict=True):
                self.assertEqual(r.keys(),d.keys())
                for k,x in d.items():
                    if isinstance(x,str):self.assertEqual(x,r[k])
                    else:self.assertAlmostEqual(float(r[k]),x,delta=max(abs(x)*1e-9,1e-8))
                self.assertEqual(d['tt_screen'],1)
                self.assertEqual(d['joint100'],0)
                self.assertAlmostEqual(d['input_W'],d['tps']*d['mJ_token']/1000)
                w=sum(x for k,x in d.items() if k.endswith('_mW') and k!='margin_mW')
                self.assertAlmostEqual(d['input_W'],w/1000)

    def test_rail_substitution(self):
        for r in cases():
            m,g,p=(int(r[k]) for k in ('model_B','groups','period'))
            key=dict(model_B=m,groups=g,period=p)
            saved=pick(ROM/'energy.csv',**key,packing='dense',parallel=896)
            for mode in ('quantized','random'):
                for pattern in ('array','encoded'):
                    d=integrate(r,mode,pattern)
                    rom=sum(d[k+'_mW'] for k in ('storage_idle','wake','read'))
                    self.assertAlmostEqual(rom,float(saved['ROM_input_mW']),6)
                    # Independent delta from the 2 fF control using full digital
                    # windows and the analog-only change in the matched table.
                    t,E,n,c=integrate(r,mode,pattern,details=True)
                    _,a,b,*_=replay(m,g,.85,16,'serial',1)
                    on=t-a-b
                    window=pick(PHY/('encoded_group.csv' if pattern=='encoded' else 'group.csv'),
                                period=138,mode='quiet')
                    static=scalar(window,'combined_delta_mW')
                    def fee(cadence):
                        by=pick(PHY/('encoded_group.csv' if pattern=='encoded' else 'group.csv'),
                                period=cadence,mode=mode)
                        # mW * ns yields pJ. Remove idle in the busy window.
                        return (scalar(by,'combined_delta_mW')-static)*cadence*6
                    inc=np.interp(p,[138,196],[fee(138),fee(196)])
                    predicted=(on*g*static*.001+n*int(r['trios'])*g*inc*1e-9).sum()/t.sum()/ETA
                    shift=float(saved['replaced_input_W'])-float(saved['cadence_input_W'])
                    self.assertAlmostEqual(d['input_W'],d['prev_W']+shift+predicted,7)

    def test_digital_against_billed_bits(self):
        for p in (138,196):
            r=scenario(8,56,p)
            for mode in ('random','quantized'):
                t,E,n,c=integrate(r,mode,'encoded',details=True)
                _,a,d,*_=replay(8,56,.85,16,'serial',1)
                joint=pick(PHY/'encoded_group.csv',mode=mode,period=p)
                idle=pick(PHY/'encoded_group.csv',mode='quiet',period=p)
                leak=sum(scalar(pick(ROOT/'predictive/reader/power.csv',build=b,corner='TT',
                    mode='quiet',period=138,load_fF=x),'leakage_mW') for b,x in [('tx',5),('both',30)])
                bits=int(r['padded_weights'])*4.25
                active=bits*scalar(joint,'incremental_pJ_payload_bit')*1e-9*n
                static=56*((t-a-d)*scalar(idle)+(a+d)*(.45+leak))*.001
                np.testing.assert_allclose(active+static,c['switching']+c['analog_floor']+c['endpoint'],
                                           rtol=1e-8,atol=1e-7)
if __name__=='__main__': unittest.main()
