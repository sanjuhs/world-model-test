"""Offline checks, including regenerated SPICE input digests. Device models stay external."""
import hashlib
import math
import sys
import unittest
from pathlib import Path
import numpy as np

from architectures import HERE, rows, constraints, speed, work_energy
import estimate
import options
import target
sys.path.insert(0,str(HERE/'clock'))
import forward,join,handoff,slow


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


class TestStudy(unittest.TestCase):
    def table(self,name,gen):
        stored=rows(name)
        generated=list(gen)
        self.assertEqual(len(stored),len(generated))
        for a,b in zip(stored,generated):
            self.assertEqual(list(a),list(b))
            for k,v in b.items():
                if v is None or isinstance(v,str):
                    self.assertEqual(a[k],v or '')
                else:
                    self.assertTrue(math.isclose(float(a[k]),v,rel_tol=2e-9,abs_tol=1e-11), (k,v,a[k]))

    def test_clocks(self):
        actual=rows('clock/results.csv')
        self.assertEqual(len(actual),90)
        self.assertEqual(sum(int(r['pass_screen']) for r in actual),88)
        for p,r in zip(forward.cases(),actual):
            self.assertEqual(digest(forward.deck(p)),r['hash'])
            self.assertAlmostEqual(sum(float(r[k+'_mW']) for k in forward.RAILS),float(r['total_mW']),places=7)
            self.assertAlmostEqual(float(r['array_W']),float(r['total_mW'])*.512/p.lanes)
            if r['pass_screen']=='1':
                self.assertEqual(int(r['verified_edges']),forward.N)
                self.assertLessEqual(float(r['worst_width_error_ps']),.15*p.ui)
            else:
                self.assertFalse(r['fJ_raw_bit'])

    def test_joined(self):
        fixed=[join.Job(1,.8,'random',phase,cq,mode='ss125',nbytes=8)
               for phase in (250,100) for cq in (244,497)]
        try:
            for name,jobs in [('joined',list(join.jobs())),('handoff',list(handoff.cases())),
                              ('slow',list(slow.cases())),('fixed',fixed)]:
                data=rows('clock/'+name+'.csv')
                self.assertEqual(len(data),len(jobs))
                for j,r in zip(jobs,data):
                    join.link.CORE=1.08 if j.mode=='ss125' else 1.2
                    deck,c,bits,_=join.make(j)
                    self.assertEqual(digest(deck),r['sha256'])
                    self.assertEqual(int(r['checked']),bits.size)
                    self.assertEqual(int(r['transitions']),np.count_nonzero(np.roll(bits,1,axis=0)!=bits))
                    local=sum(float(r[k+'_fJ']) for k in (*join.link.RAILS,'mux_core'))
                    fwd=sum(float(r['forward_'+k+'_fJ']) for k in forward.RAILS)
                    self.assertAlmostEqual(local+fwd,float(r['active_fJ']),places=5)
                    if r['pass_screen']=='1':
                        self.assertTrue(all(r[k]=='0' for k in ('errors','guard_errors','pair_errors')))
                        self.assertGreaterEqual(float(r['pad_margin_mV']),25)
                        self.assertEqual(int(r['clock_edges']),len(bits))
        finally:
            join.link.CORE=1.2

    def test_step(self):
        data=rows('clock/joined.csv')
        for cap in (.8,3.2):
            main=estimate.one(data,mode='main',pF=cap,gbps=2,traffic='random')
            fine=estimate.one(data,mode='fine',pF=cap)
            self.assertLess(abs(float(fine['active_fJ'])/float(main['active_fJ'])-1),.001)
            self.assertEqual(main['pass_screen'],fine['pass_screen'])

    def test_timing(self):
        self.table('screen.csv',estimate.check_timing())
        r=rows('screen.csv')
        self.assertEqual(len(r),28)
        good=[x for x in r if x['phase_ps']=='250' and x['lane_Gbps']=='1']
        self.assertEqual(len(good),6)
        self.assertTrue(all(x['combined_screen']=='1' for x in good))
        self.assertFalse(any(x['combined_screen']=='1' and x['lane_Gbps']=='3' for x in r))
        self.assertEqual(estimate.one(rows('clock/handoff.csv'),mode='direct_sel',gbps=2,cq_ps=410)['errors'],'18')

    def test_rails_and_input(self):
        reader=list(estimate.parts())
        self.table('reader.csv',reader)
        self.table('system.csv',estimate.full(reader))
        self.table('fast_cost.csv',estimate.fast(reader))
        for r in reader:
            total=sum(r[k] for k in ('digital_W','serializer_W','tx_core_W','tx_wire_W',
                                     'rx_ref_W','rx_local_clock_W','forward_clock_W'))
            self.assertAlmostEqual(r['reader_W'],total)
            self.assertAlmostEqual(1000*total/r['payload_Gbps'],r['reader_pJ_payload_bit'])
        for r in estimate.full(reader):
            self.assertAlmostEqual(r['rails_W'],sum(r[k] for k in ('dense_W','attention_W','ROM_W','KV_W',
                'misc_W','common_W','buffers_W','reserve_W','reader_W')))
            self.assertAlmostEqual((r['input_W']-r['low_rail_subset_W']/r['IO_efficiency'])*.9+r['low_rail_subset_W'],r['rails_W'])
            self.assertAlmostEqual(r['input_mJ_token'],r['input_W']*100)
            self.assertEqual(r['remaining_extra_core_W']>0,r['input_W']<1)

    def test_streaming(self):
        self.table('target.csv',target.target())
        self.assertGreater(float(estimate.one(rows('target.csv'),context=2048,mode='burst')['p95_rate']),10)
        self.assertLess(float(estimate.one(rows('target.csv'),context=2048,mode='fixed_duty')['mean_tps']),10)
        self.table('speed.csv',speed())
        self.table('partial_energy.csv',work_energy())
        self.table('requirements.csv',constraints())
        self.table('options.csv',options.options())
        self.assertEqual(len(rows('speed.csv')),1296)
        for r in rows('speed.csv'):
            self.assertLess(float(r['mean_tps']),float(r['raw_link_ceiling_tps']))
            self.assertLess(float(r['target_weight_GBs']),float(r['link_GBs']))
        self.assertEqual(estimate.one(rows('requirements.csv'),model_B=8,tokens_s=150,lane_Gbps=2)['minimum_data_wires'],'2590')


if __name__=='__main__':
    unittest.main(verbosity=2)
