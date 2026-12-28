"""Independent rail, event-count and true per-token accounting checks."""
import unittest
from budget_strip import (ROOT,HERE,scenario,ref,pick,rows,fast,many,single,stress,ETA,scalar,np,
                          memory,direct,cartridge)
from offset import results as launches,activity,geometry
from stripe_order import traces,plans

class Stripes(unittest.TestCase):
    def checkfile(self,name,new):
        for a,b in zip(rows(HERE/(name+'.csv')),new,strict=True):
            self.assertEqual(a.keys(),b.keys())
            for k,x in b.items():
                if isinstance(x,str):self.assertEqual(a[k],x)
                else:self.assertAlmostEqual(float(a[k]),x,delta=max(1e-9,abs(x)*2e-9))

    def test_schedule(self):
        a,b=traces()
        for name,gen in [('activity',a),('schedule',b),('plans',plans()),('offset',launches()),
                         ('offset_activity',activity()),('offset_plans',geometry())]:
            self.checkfile(name,gen)
        for r in geometry():
            self.assertEqual(r['read_B']-r['wire_B'],r['groups']*240)
            self.assertLess(-r['first_wake_ns'],4608 if r['groups']>=48 else 1536)
            self.assertGreater(r['spare_between_wakes_ns'],62000)
            self.assertGreaterEqual(r['macros']*16384,r['read_B'])
            self.assertLess(r['macros']*16384-r['read_B'],r['active']*16384)
        fault=ok=0
        for x in rows(HERE/'loop.csv'):
            self.assertEqual(int(x['peak_reads']),2)
            self.assertEqual(int(x['reads64']),3342)
            self.assertEqual(x['error'],x['injected'])
            self.assertEqual(int(x['commits']),12*(1-int(x['error'])))
            if int(x['error']):fault+=1
            else:ok+=1
        self.assertEqual((ok,fault),(18,2))

    def test_csv(self):
        for name,gen in [('fast',many),('single',single),('stress',stress)]:
            self.checkfile(name,gen())
            for d in gen():
                flow=sum(v*.001 for k,v in d.items() if k.endswith('_mW'))+d.get('other_W',0.)
                self.assertAlmostEqual(flow,d['input_W'])
                self.assertAlmostEqual(d['mJ_token']*d.get('paced_tps',d.get('tps'))*.001,d['input_W'])
                if name!='single':
                    self.assertEqual(d['joint100'],0)
                    self.assertEqual(d['joint150'],0)

    def test_whole_reply(self):
        for m,g,p in ((8,48,196),(8,56,138),(8,72,163),(14,96,196)):
            r=scenario(m,g,p)
            for mode in ('random','quantized'):
                tok=fast(r,mode)
                t,n,c=fast(r,mode,detail=True)
                bits=int(r['padded_weights'])//4096*138*128
                billed=bits+g*1920
                self.assertAlmostEqual(tok['route_mW'],n.sum()*billed*tok['tree_pJ_bit']*1e-6/t.sum()/ETA)
                lib=pick(ROOT/'storage-service/limits.csv',corner='TT1P2V85CCTYP')
                cost=float(lib['dynamic_pJ_read'])+float(lib['clk_fF'])*.001*1.2**2
                self.assertAlmostEqual(tok['ROM_mW'],n.sum()*billed/64*cost*1e-6/t.sum()/ETA)
                # Calibrate from an entire active gate replay rather than a per-bit field.
                def gate(a,j):
                    return pick(HERE/'gear/power.csv',mode=a,period=j,build='g15',load_fF=5,corner='tt')
                busy=gate(mode,p)
                price=(scalar(busy)-scalar(gate('quiet',138)))*int(busy['cycles'])*2/int(busy['raw_bits'])
                self.assertAlmostEqual(tok['gear_mW'],n.sum()*billed*price*1e-6/t.sum()/ETA,6)
                swing=pick(HERE/'link/channel.csv',corner='tt',pattern=mode)
                idle=pick(ROOT/'translation/array.csv',corner='tt',pattern='idle')
                fJ=scalar(swing,'total_fJ')-scalar(idle,'total_fJ')
                self.assertAlmostEqual(tok['wire_mW'],n.sum()*bits*fJ*1e-9/t.sum()/ETA)
                self.assertTrue(set(c).isdisjoint({'storage_idle','read','endpoint','switching'}))

    def test_direct(self):
        for d in single():
            m,g,p=ref(d).values()
            source=direct(m,g,p,d['mode'],attention_util=.70,phase=d['phase'],overlap=bool(d['overlap']))
            self.assertAlmostEqual(d['old_W'],source['input_W'])
            self.assertAlmostEqual(d['other_W'],source['input_W']-.001*sum(
                source[k+'_mW'] for k in ('ROM','tx','wake')))
            self.assertEqual(source['deadline_hits'],d['hits'])
            if m==14:self.assertGreater(d['grid_pct'],100)

    def test_electrical_boundaries(self):
        cap=max(float(r['cap_fF']) for r in rows(HERE/'gear/pins.csv') if r['build']=='g15')
        self.assertLess(cap,10)
        for geometry_table in ('reserve10','choice10','choice_detour'):
            for route in rows(HERE/'paths'/(geometry_table+'.csv')):
                self.assertLess(float(route['max_ss_ns']),25.)
                self.assertLess(float(route['ss_slew_ns']),.4)
        for corner in ('tt','ss','ff'):
            port=pick(HERE/'gear/inputs.csv',build='g15',cycles=15,corner=corner,min_ns='0.200',
                      max_ns='25.0',slew_max_ns='0.400')
            self.assertEqual(int(port['timing_ok']),1)
            self.assertGreater(float(port['latest_data_ns']),29.)
        for x in rows(HERE/'link/channel.csv'):
            self.assertLess(float(x['max_input_fF']),5.)
            self.assertEqual(int(x['wide_ok']),1)
if __name__=='__main__':unittest.main()
