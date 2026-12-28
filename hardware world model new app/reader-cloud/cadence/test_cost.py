import unittest
import numpy as np
from cost import D,ETA,evaluate,terminals,pick,rows,sweep,examples,ASIC,scalar,NET,replay,profile,sleep
from frontier import experiments
from cluster import estimate

class Integration(unittest.TestCase):
    def test_events(self):
        for r in rows(D/'passes.csv'):
            g=int(r['groups'])
            self.assertEqual(g*int(r['trios'])*12288,int(r['padded_weights']))
            self.assertEqual(int(r['reads']),int(r['writes']))
            self.assertEqual(int(r['activation_reads']),int(r['trios'])*96*g)
            self.assertLessEqual(int(r['max_slots']),2)
            self.assertEqual(int(r['activation_macros']),g)
            self.assertGreaterEqual(int(r['dwell_spare']),0)

    def test_ledger(self):
        for table,n,gen in [('cost',984,sweep),('alternatives',468,examples),('deadlines',996,experiments)]:
            a=rows(D/(table+'.csv'))
            self.assertEqual(len(a),n)
            for old,new in zip(a,gen(),strict=True):
                self.assertEqual(set(old),set(new))
                for k,x in new.items():
                    if isinstance(x,str):self.assertEqual(old[k],x)
                    else:self.assertAlmostEqual(float(old[k]),x,delta=max(abs(x)*1e-9,1e-9))
                rate=new['rate' if table=='deadlines' else 'tps']
                self.assertAlmostEqual(rate*new['mJ_token']*.001,new['input_W'])
                if table=='deadlines':
                    for lim in ('100','150'):
                        self.assertLessEqual(new['paced'+lim+'_joint'],new['meet'+lim])
                        self.assertLessEqual(new['joint'+lim],new['meet'+lim])
                else:
                    parts=sum(v for k,v in new.items() if k.endswith('_mW') and k!='margin_mW')
                    self.assertAlmostEqual(parts/1000,new['input_W'])
                    self.assertAlmostEqual(new['excluding_ROM_reads_and_link_W'],
                        new['input_W']-(new['ROM_mW']+new['data_mW']+new['interface_mW'])*.001)

    def test_reference(self):
        # Compare the old controller and same 196 cadence with the prior
        # 7 nm replacement, adjusting only the conservative final drain.
        for m,g in ((8,48),(8,56),(8,64),(8,72),(8,84),(14,96)):
            style='original' if g==72 else 'ordered'
            r=pick(D/'passes.csv',model_B=m,groups=g,layout=style,guard=40,period=196)
            prev=pick(NET/'passes.csv',model_B=m,groups=g,layout=style,period=196,offset=196,
                      latency=1,banked=1,direction=-1 if g==72 else 1)
            t,e,n,c=evaluate(r,front='goal',control='old',return_trials=True)
            t0,e0,n0=estimate(m,g,'random',trials=True)
            extra=n*6e-6*(int(r['tail_cycles'])-int(prev['tail_cycles']))
            np.testing.assert_array_equal(n,n0)
            np.testing.assert_allclose(t,t0+extra,rtol=0,atol=1e-8)
            # Each additional idle ms costs only the static rail power.
            self.assertGreaterEqual(extra.min(),0)
            self.assertTrue(np.all(np.abs(e-e0)<.6*extra+1e-7))
            self.assertTrue(np.all(e>=e0-1e-7))

    def test_digital_whole_pass(self):
        # Recover the energy from the full accounting after removing all analog
        # and phase charges. Independently count payload from padded weights.
        for m,g in ((8,48),(8,56),(14,96)):
            for p in (138,196):
                row=pick(D/'passes.csv',model_B=m,groups=g,period=p,layout='ordered',guard=32)
                for mode in ('quantized','random'):
                    for rx in ('both','base'):
                        t,e,n,c=evaluate(row,mode,rx=rx,return_trials=True)
                        _,a,d,*_=replay(m,g,.85,16,'serial',1)
                        key=dict(tx='tx',rx=rx,tx_fF=2,rx_fF=30,period=p)
                        paced=pick(ASIC/'reader/pairs.csv',mode=mode,**key)
                        quiet=pick(ASIC/'reader/pairs.csv',mode='quiet',**key)
                        bits=int(row['padded_weights'])*4.25
                        leak=sum(scalar(pick(ASIC/'reader/power.csv',build=b,load_fF=f,mode='quiet',
                            corner='TT',period=138),'leakage_mW') for b,f in (('tx',2),(rx,30)))
                        dynamic=n*bits*scalar(paced,'incremental_pJ_bit')/1e9
                        mixed=profile(mode)
                        parked,_,saved=sleep()
                        awake=scalar(quiet)+mixed['analog_idle_mW']+mixed['strobe_mW']+1.2
                        stopped=leak+.45+parked+1.2-saved
                        total=g*((t-a-d)*awake+(a+d)*stopped)/1000+dynamic
                        np.testing.assert_allclose(c['interface'],total,rtol=2e-9,atol=1e-7)

    def test_controls(self):
        for p in (138,196):
            inc,q,leak=terminals('random',p)
            r=pick(ASIC/'reader/pairs.csv',tx='tx',tx_fF=2,rx='both',rx_fF=30,mode='random',period=p)
            self.assertAlmostEqual(q+inc/(p*6e-9),scalar(r),7)
            self.assertLess(leak,q)
            self.assertAlmostEqual(inc*1e9/(3*136*128),scalar(r,'incremental_pJ_bit'),8)
        r=pick(D/'passes.csv',model_B=8,groups=56,layout='ordered',guard=32,period=138)
        fast=evaluate(r)
        self.assertAlmostEqual(fast['tps'],152.95022,4)
        self.assertEqual(fast['joint150'],0)
        self.assertLess(evaluate(r,sink='one')['tps'],71)
        self.assertLess(evaluate(r,sink='four')['tps'],fast['tps'])
        self.assertGreater(evaluate(r,sink='four')['input_W'],fast['input_W'])
        self.assertLess(fast['ROM_pJ_limit'],0)
        self.assertGreater(fast['excluding_ROM_reads_and_link_W'],.90)
        self.assertGreater(evaluate(r,phase=2)['input_W'],fast['input_W'])
        self.assertLess(evaluate(r,clocks='private')['input_W'],fast['input_W'])

if __name__=='__main__':unittest.main()
