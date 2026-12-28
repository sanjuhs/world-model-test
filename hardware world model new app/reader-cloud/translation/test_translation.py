"""Offline extraction, provenance, accounting and negative controls."""
import hashlib,unittest
from dataclasses import replace
import numpy as np
from budget import HERE,read,only,pins,groups,paired,check_cells
from cells import integral,a
import encoded,channel


class Interfaces(unittest.TestCase):
    def test_cells(self):
        t=np.arange(0.,10.)
        self.assertAlmostEqual(integral(t,t,.5,7.5),28000)
        records=read(HERE/'cells.csv')
        self.assertEqual(len(records),91)
        self.assertEqual(len(read(HERE/'sizing.csv')),135)
        for r in records+read(HERE/'sizing.csv'):
            self.assertAlmostEqual(float(r['total_fJ_edge']),
                float(r['hi_fJ_edge'])+float(r['lo_fJ_edge']),places=6)
        self.assertTrue(float(only(HERE/'cells.csv',variant='direct',pvt='tt')['static_d1_nW'])>9000)
        self.assertEqual(int(only(HERE/'cells.csv',variant='basic',pvt='ss')['errors']),4)
        self.assertTrue(all(r['errors']=='0' for r in read(HERE/'cells.csv',variant='stack')))
        self.assertLess(float(only(HERE/'cells.csv',variant='stack',pvt='tt')['static_d1_nW']),2.)

    def test_pins(self):
        for r in pins():
            self.assertTrue(0<r['tx_balance_fF']<1.2)
            self.assertTrue(2.8<r['rx_balance_fF']<3.2)
        for f,expected in [('channel',12),('loads',12),('tap',21),('array',5),('encoded',4)]:
            all_rows=read(HERE/(f+'.csv'))
            self.assertEqual(len(all_rows),expected)
            for r in all_rows:
                E=sum(float(r[k+'_fJ']) for k in a.RAILS+('tx_lo','rx_lo'))
                self.assertAlmostEqual(E,float(r['total_fJ']),delta=2e-6)
                self.assertAlmostEqual(float(r['refbias_fJ'])*int(r['lanes'])*.002,.45,delta=.0001)
                passed=bool(int(r['pass_screen'])) and not int(r['transition_errors']) and bool(int(r['toggles']))
                if passed:
                    passed=270<=float(r['first_ps'])<=float(r['last_ps'])<=500 and (
                       5<=float(r['slew_min_ps'])<=float(r['slew_max_ps'])<=100)
                self.assertEqual(int(r['wide_ok']),int(passed))
        for tag in ('tt','ss'):
            r=only(HERE/'channel.csv',corner=tag,variant='boost')
            fine=only(HERE/'loads.csv',corner=tag,variant='boost',load_fF=10)
            self.assertLess(abs(float(r['slew_max_ps'])-float(fine['slew_max_ps'])),.3)
            self.assertLess(abs(float(r['total_fJ'])/float(fine['total_fJ'])-1),.00025)
            self.assertEqual(r['wide_ok'],'1')
        self.assertEqual(only(HERE/'channel.csv',corner='ss',variant='plain')['wide_ok'],'0')
        self.assertEqual(only(HERE/'loads.csv',corner='ss',variant='boost',load_fF=15)['wide_ok'],'0')

    def test_trace_alignment(self):
        for info,bits in encoded.samples():
            mode=info['pattern']
            self.assertEqual(info['phase_selected_count'],info['phase_median_count'])
            self.assertEqual(info['serial_selected_count'],info['serial_median_count'])
            gate=only(HERE/'encoded_gate.csv',pattern=mode)
            self.assertEqual(gate['trace_sha256'],info['trace_sha256'])
            self.assertEqual(gate['mismatches'],'0')
            for r in read(HERE/'encoded.csv',pattern=mode):
                self.assertEqual(r['trace_sha256'],info['trace_sha256'])
                for k in range(4):
                    self.assertEqual(info[f'word{k}_hex'],r[f'word{k}_hex'])
                self.assertEqual(int(r['toggles']),info['phase_selected_count'])
        for r in read(HERE/'encoded.csv'):
            self.assertEqual(int(r['raw_bits']),512)
            self.assertEqual(int(r['wide_ok']),1)
            self.assertEqual(int(r['nominal_ok']),int(r['corner']=='tt'))
            self.assertGreater(float(r['margin_mV']),25)

    def test_netlist_identity(self):
        for f in ('channel','loads','tap','array','encoded'):
            for r in read(HERE/(f+'.csv')):
                idle=r['pattern']=='idle'
                n=int(r['lanes'])
                cap=float(r['load_fF'])
                cap=int(cap) if cap.is_integer() else cap
                c=replace(channel.params(r['corner']),nbytes=2,lanes=n,pattern=r['pattern'],
                          output_fF=cap,step_ps=int(r['step_ps']))
                if f=='encoded':
                    b=encoded.phases([int(r[f'word{x}_hex'],16) for x in range(4)])
                else:
                    b=np.zeros((8,n),dtype=int) if idle else a.payload(c)
                deck=channel.make(c,r['variant'],b).replace('PWL(0 0.0)','0')
                self.assertEqual(hashlib.sha256(deck.encode()).hexdigest(),r['sha256'])

    def test_accounting(self):
        for expected,r in zip(paired(),read(HERE/'paired.csv'),strict=True):
            self.assertAlmostEqual(expected['delta_fJ'],float(r['delta_fJ']),places=6)
            self.assertAlmostEqual(expected['delta_mW'],float(r['delta_mW']),places=6)
        for expected,r in zip(check_cells(),read(HERE/'check_cells.csv'),strict=True):
            self.assertAlmostEqual(expected['underestimate_fraction'],float(r['underestimate_fraction']),places=8)
            self.assertTrue(.13<expected['underestimate_fraction']<.16)
        for flag,name in ((False,'group.csv'),(True,'encoded_group.csv')):
            self.compare_groups(flag,name)

    def compare_groups(self,flag,name):
        for expected,r in zip(groups(flag),read(HERE/name),strict=True):
            self.assertAlmostEqual(expected['total_mW'],float(r['total_mW']),places=7)
            self.assertAlmostEqual(float(r['total_mW']),
                sum(float(r[k+'_mW']) for k in ('tx','rx','analog')),places=7)
            if r['mode']!='quiet':
                self.assertAlmostEqual(float(r['payload_Gbps'])*float(r['full_pJ_payload_bit']),
                                       float(r['total_mW']),places=6)


if __name__=='__main__':
    unittest.main()
