"""Validate captures, load screens and power accounting independently."""
import unittest
from price_handoff import HERE,CASES,ETA,pick,rows,new,sweep,tx,rx,gate,anchor
from system_cost import scenario,engine
from margins import profile
from gate import sleep

def cases(name):return rows(HERE/(name+'.csv'))

class Checks(unittest.TestCase):
    def test_clocks(self):
        traces=cases('activity')
        self.assertEqual(len(traces),51)
        for r in traces:
            stages=2 if r['build']=='fast16' else 3
            words=1632 if '_' in r['mode'] else 0 if r['mode']=='quiet' else 816
            self.assertEqual(int(r['dffs']),949)
            self.assertEqual(int(r['gated']),[512,896][stages-2])
            self.assertEqual(int(r['gated_rises']),words*128*stages)
            self.assertEqual(int(r['fast']),3*int(r['slow']))
            self.assertEqual(int(r['all_rises']),int(r['gated_rises'])+
                             (89+384*(3-stages))*int(r['slow']))

    def test_screen(self):
        self.assertEqual(len(cases('timing')),27)
        self.assertEqual(len(cases('windows')),216)
        self.assertEqual(len(cases('chain')),57)
        for t in ('timing','windows','chain'):
            for r in cases(t):
                ok=int(r['violations'])==0 and min(float(r['setup_ns']),float(r['hold_ns']))>=0
                self.assertEqual(int(r['ok']),int(ok))
        for c in ('tt','ss','ff'):
            b=pick(HERE/'timing.csv',build='loaded16',corner=c)
            self.assertEqual(b['ok'],'1')
            self.assertGreater(float(b['early_ns']),.1)
            self.assertLess(float(b['late_ns']),1.5)
            self.assertLess(float(b['max_slew_ns']),.5)
            self.assertGreater(float(b['min_slew_ns']),.025)
            for name,limit in [('loaded16',1.1),('tap16',1.5)]:
                self.assertEqual(pick(HERE/'chain.csv',build=name,corner=c,latest_ns=limit)['ok'],'1')
        self.assertEqual(pick(HERE/'chain.csv',build='loaded16',corner='ss',latest_ns=1.2)['ok'],'0')
        self.assertEqual(pick(HERE/'windows.csv',build='both16',corner='ss',load_fF=100,late_ns=.92)['ok'],'0')

    def test_receivers(self):
        pins=cases('sinks')
        self.assertEqual(len(pins),1965)
        for b in ('loaded16','tap16'):
            relevant=[r for r in pins if r['build']==b]
            self.assertEqual(len(relevant),393)
            for r in relevant:
                ceiling=200 if r['fanout']=='9' else 100
                self.assertLess(float(r['sink_fF']),ceiling)
        a=HERE.parent/'phy/drive/ports.csv'
        for c in ('tt','ss','ff'):
            for p in ('rx_data','rx_start','rx_valid','rx_error'):
                r=pick(a,build='hf16-102-24',corner=c,port=p,load_fF=100)
                self.assertGreater(float(r['min_arrival_ns']),.2)
                self.assertLess(float(r['max_arrival_ns']),1.05)
                self.assertGreater(float(r['min_slew_ns']),.025)
                self.assertLess(float(r['max_slew_ns']),.25)

    def test_meter(self):
        self.assertEqual(len(cases('power')),234)
        for r in cases('power'):
            self.assertEqual(r['missing'],'0')
            subtotal=sum(float(r[k]) for k in ('internal_mW','switching_mW','leakage_mW'))
            self.assertAlmostEqual(float(r['total_mW']),subtotal,delta=3e-5)
        for mode in ('random','quantized'):
            l=float(gate('quiet')['total_mW'])
            p=float(gate(mode)['total_mW'])
            f=float(pick(HERE/'power.csv',build='loaded16',corner='tt',method='paced',
                         mode=mode+'_138')['total_mW'])
            self.assertAlmostEqual((p-l)*196/(138*(f-l)),1,delta=.01)

    def test_substitutions(self):
        table=cases('updated')
        expected=list(sweep())
        self.assertEqual(len(table),174)
        for r,d in zip(table,expected,strict=True):
            for k,v in d.items():
                if isinstance(v,str):self.assertEqual(v,r[k])
                else:self.assertAlmostEqual(float(r[k]),v,delta=max(abs(v)*1e-9,1e-9))
            self.assertAlmostEqual(d['input_W']*1000,d['mJ_token']*d['tps'])
            delta=sum(v for k,v in d.items() if k.endswith('_mW'))
            self.assertAlmostEqual(d['prior_W']+delta*.001,d['input_W'])
            self.assertEqual(d['both150'],0)
            if d['compute']=='tap16':
                self.assertLess(d['bridge_delta_mW'],0)
            else:
                self.assertEqual(d['bridge_delta_mW'],0)
        for m,g in CASES:
            for mode in ('quantized','random'):
                d=new(m,g,mode,'tap16')
                t,_,n,_=scenario(m,g,d['layout'],mode,'tap16',trials=True)
                geo=anchor(m,g,mode,'tap16')[0]
                # Net difference in bridge power by clock duty, counting
                # gated slots in the new trace and unstalled slots in the old.
                a=geo['trios']*n.sum()*6e-6/t.sum()
                q=float(gate('quiet')['total_mW'])
                fresh=q+(float(gate(mode)['total_mW'])-q)*a*196
                def prev(tag):
                    return float(pick('bridge-eco/bridge.csv',variant='retimed',corner='tt',activity=tag)['total_mW'])
                old=prev('quiet')+(prev(mode)-prev('quiet'))*a*137
                self.assertAlmostEqual(d['bridge_delta_mW'],(fresh-old)*g/ETA,places=6)

if __name__=='__main__':unittest.main()
