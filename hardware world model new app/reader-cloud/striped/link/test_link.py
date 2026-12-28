"""Cross-check gate timing bounds, serialized stimuli, supply sums and input charge."""
from hashlib import sha256
from dataclasses import replace
import unittest
import numpy as np
from gearbox import a,channel,HERE,BOUNDARY,read,only,phases,source
from reduce import limits,summarize,difference

class Link(unittest.TestCase):
    def test_launch(self):
        for build in ('g15','g30'):
            for tag in ('tt','ss','ff'):
                sta=only(HERE.parent/'gear/timing.csv',build=build,corner=tag,load_fF=5)
                self.assertEqual(sta['timing_ok'],'1')
        rows=read(HERE/'launch.csv')
        self.assertEqual(len(rows),8)
        for r,raw in zip(rows,limits(),strict=True):
            self.assertGreater(float(r['before_select_ps']),0)
            self.assertAlmostEqual(float(r['before_select_ps']),raw['before_select_ps'])
            self.assertAlmostEqual(float(r['last_ps']),raw['last_ps'],places=4)
        self.assertEqual(len(list(summarize())),16)
        for r,raw in zip(read(HERE/'loads.csv'),summarize(),strict=True):
            self.assertAlmostEqual(float(r['max_input_fF']),raw['max_input_fF'],places=6)
            self.assertGreater(float(r['remaining_fF']),0)

    def test_trace(self):
        for row in read(HERE/'channel.csv'):
            tag=row['corner']
            pattern=row['pattern']
            r=only(BOUNDARY/'encoded.csv',corner=tag,pattern=pattern)
            for p in (138,163,196):
                offsets=only(HERE.parent/'offset.csv',mode=pattern,beats=1656,period=p)
                self.assertEqual(r['trace_sha256'],offsets['trace_sha256'])
            bits=phases([int(r[f'word{k}_hex'],16) for k in range(4)])
            c=replace(channel.params(tag),pattern=pattern,nbytes=2)
            deck,drivers=source(c,bits)
            self.assertEqual(sha256(deck.encode()).hexdigest(),row['sha256'])
            self.assertEqual(len(drivers),128)
            self.assertNotIn('tx_lo',deck)
            self.assertEqual(deck.count('tx_mux inv\n'),160)
            self.assertEqual(deck.count('rx_core rx_lo sense'),128)
            for p in range(4):
                self.assertEqual(sum(x[2]==p and x[4]==.5 for x in drivers),16)
            values=read(HERE/'charge.csv',corner=tag,pattern=pattern)
            self.assertEqual(len(values),int(r['toggles']))
            expected={(i//4,int(j),i%4):int(bits[i,j])-int(bits[i-4,j])
                    for i in range(16) for j in np.flatnonzero(bits[i]!=bits[i-4])}
            observed={}
            for edge in values:
                idx=tuple(int(edge[k]) for k in ('cycle','lane','phase'))
                observed[idx]=int(edge['change'])
                cap=float(edge['input_fC'])*int(edge['change'])/c.core
                self.assertAlmostEqual(float(edge['effective_fF']),cap,places=6)
                self.assertGreater(cap,0)
                self.assertLess(cap,5)
            self.assertEqual(expected,observed)

    def test_energy(self):
        rows=read(HERE/'channel.csv')
        self.assertEqual(len(rows),4)
        self.assertEqual(len(read(HERE/'charge.csv')),992)
        for saved,raw in zip(read(HERE/'delta.csv'),difference(),strict=True):
            self.assertAlmostEqual(float(saved['delta_mW_196']),raw['delta_mW_196'],places=8)
            self.assertAlmostEqual(float(saved['other_rails_delta_fJ']),raw['other_rails_delta_fJ'],places=7)
        for r,d in zip(rows,difference(),strict=True):
            for field in ('errors','guard_errors','delayed_errors','transition_errors'):
                self.assertEqual(int(r[field]),0)
            self.assertEqual(int(r['raw_bits']),512)
            self.assertTrue(270<=float(r['first_ps'])<=float(r['last_ps'])<=500)
            self.assertTrue(5<=float(r['slew_min_ps'])<=float(r['slew_max_ps'])<=100)
            self.assertGreaterEqual(float(r['margin_mV']),25)
            self.assertEqual(r['wide_ok'],'1')
            total=sum(float(r[rail+'_fJ']) for rail in a.RAILS+('rx_lo',))
            self.assertAlmostEqual(total,float(r['total_fJ']),delta=2e-6)
            self.assertAlmostEqual(total*.064,d['full_mW'],delta=2e-6)
            self.assertAlmostEqual(d['delta_mW_138'],float(r['group_delta_mW']),delta=2e-6)
            self.assertAlmostEqual(d['delta_mW_196']*196,d['delta_mW_138']*138)
            self.assertLess(abs(float(r['refbias_fJ'])*.064-.45),.0001)

if __name__=='__main__':
    unittest.main()
