"""Regression checks for the 32-wire deck, power integrals and handoff."""
import csv
import hashlib
import unittest

import numpy as np

import array32 as a
import handoff as h


def read(name):
    with (a.HERE/name).open() as f:
        return list(csv.DictReader(f))


class Checks(unittest.TestCase):
    def test_replay_order(self):
        with a.base.PAYLOADS.open() as f:
            raw=list(csv.DictReader(f))
        for c in h.confirm_cases():
            b=a.payload(c)
            seq=[r for r in raw if r['traffic']==c.pattern]
            self.assertEqual(b.shape,(16,32))
            for j in range(32):
                for k in range(2):
                    expected=int(seq[4*k+j//8][f'lane{j%8}'])
                    self.assertEqual(sum(int(b[8*k+s,j])<<s for s in range(8)),expected)

    def test_device_counts(self):
        c=a.TT
        text=a.deck(c,a.payload(c))
        self.assertEqual(text.count(' rx_core sense\n'),128)
        self.assertEqual(text.count(' tx_core tx_io driver '),32)
        self.assertEqual(text.count(' tx_mux hold\n'),64)
        self.assertEqual(text.count('\nCadj'),31)
        self.assertEqual(text.count('\nVos'),128)
        self.assertIn('Rtop refbias ref 100',text)
        self.assertIn('Cdec dec 0 10p',text)
        self.assertEqual(set(np.unique(a.offsets(c))),{-.025,.025})

    def test_meter(self):
        for row in read('handoff.csv') + read('idle.csv') + read('array.csv'):
            raw=int(row['checked'])
            self.assertEqual(raw,int(row['nbytes'])*256)
            total=sum(float(row[k+'_fJ']) for k in a.RAILS)
            self.assertAlmostEqual(total,float(row['total_fJ']),delta=1e-5)
            self.assertAlmostEqual(total*64e-3,float(row['active_mW']),delta=1e-6)
            # 0.3 V across two series resistors of 2R. Includes residual kickback.
            ref_fJ=a.VIO**2/(4*float(row['ref_ohm']))/64e9*1e15
            self.assertAlmostEqual(float(row['refbias_fJ']),ref_fJ,delta=.10)

    def test_handoff(self):
        cases=h.all_cases()
        local={r['name']:r for r in read('handoff.csv')+read('idle.csv')}
        self.assertEqual(set(local),{c.name for c in cases})
        for c in cases:
            r=local[c.name]
            if c.pattern=='idle':
                text=a.deck(c,np.zeros((8,32),dtype=int)).replace('PWL(0 0.0)','0')
                self.assertEqual(int(r['payload_bits']),0)
            else:
                text=a.deck(c,a.payload(c))
                self.assertAlmostEqual(float(r['setup_slack_ps']),float(r['high_limit_ps'])-float(r['last_ps']),delta=2e-6)
                self.assertAlmostEqual(float(r['hold_slack_ps']),float(r['first_ps'])-float(r['low_limit_ps']),delta=2e-6)
                self.assertAlmostEqual(float(r['hold_slack_ps'])+float(r['capture_ps']),float(r['latest_capture_ps']),delta=2e-6)
                self.assertAlmostEqual(float(r['capture_ps'])-float(r['setup_slack_ps']),float(r['earliest_capture_ps']),delta=2e-6)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),r['sha256'])
        self.assertEqual(int(local['ss_adjust']['pass_interface']),0)
        self.assertGreater(int(local['ss_adjust']['errors']),0)
        self.assertLess(float(local['ss']['setup_slack_at_400_ps']),0)
        for name in ('tt_ports','ss_ports','tt_ports_quant','ss_ports_quant'):
            self.assertEqual(int(local[name]['pass_interface']),1)

    def test_reference_trace(self):
        active={r['name']:r for r in read('handoff.csv')}
        trace=read('sample.csv')
        for key in ('tt_ports','ss_ports'):
            window=[r for r in trace if r['name']==key]
            time=np.array([float(r['ps']) for r in window])
            reference=np.array([float(r['ref_mV']) for r in window])
            self.assertTrue((np.diff(time)>0).all())
            self.assertLess(time[-1],4000)
            self.assertAlmostEqual(np.ptp(reference),float(active[key]['ref_pp_mV']),delta=2e-6)
            for node in ('ck0_V','ck3_V'):
                level=np.array([float(r[node]) for r in window])
                self.assertEqual(len(a.base.rising(time,1-level/float(active[key]['supply_V']))),2)

    def test_phase_edges(self):
        rows=read('byphase.csv')
        for c in h.cases():
            source=a.payload(c)
            phases=[r for r in rows if r['name']==c.name]
            self.assertEqual(len(phases),4)
            for p,r in enumerate(phases):
                grp=source[p::4]
                self.assertEqual(int(r['expected_edges']),np.sum(grp!=np.roll(grp,1,axis=0)))
                if c.name.endswith('_ports'):
                    self.assertEqual(int(r['missing'])+int(r['extra']),0)

    def test_bounds(self):
        local={r['name']:r for r in read('handoff.csv')}
        for c in h.cases():
            r=local[c.name]
            lo,hi=h.BOUNDS[c.corner]
            self.assertAlmostEqual(float(r['low_limit_ps']),lo)
            self.assertAlmostEqual(float(r['high_limit_ps']),hi)
            self.assertGreaterEqual(float(r['hold_slack_ps'])+1e-6,float(r['guard_hold_ps']))
            self.assertGreaterEqual(float(r['setup_slack_ps'])+1e-6,float(r['guard_setup_ps']))
        for k in ('ss_ports_long','ss_ports_quant_long'):
            self.assertEqual(int(local[k]['errors']),0)
            self.assertLess(float(local[k]['margin_mV']),25)
            self.assertEqual(int(local[k]['pass_interface']),0)

    def test_tuned_trials(self):
        data={r['name']:r for r in read('handoff.csv')}
        for c in h.tuned_cases():
            row=data[c.name]
            self.assertEqual(int(row['checked']),512)
            self.assertEqual(int(row['pass_interface']),1)
            self.assertGreater(float(row['guard_hold_ps']),0)
            self.assertGreater(float(row['guard_setup_ps']),0)
            self.assertLess(float(row['slew_ps']),34)
            self.assertGreaterEqual(float(row['first_ps']),270)
            self.assertLess(float(row['last_ps']),430)

    def test_sweep(self):
        data=read('array.csv')
        self.assertEqual(len(data),len(list(a.cases())))
        for c,r in zip(a.cases(),data):
            self.assertEqual(r['name'],c.name)
            self.assertEqual(hashlib.sha256(a.deck(c,a.payload(c)).encode()).hexdigest(),r['sha256'])
            self.assertAlmostEqual(float(r['ref_max_mV'])-float(r['ref_min_mV']),float(r['ref_pp_mV']),delta=2e-6)
            good=(int(r['guard_errors'])==0 and int(r['delayed_errors'])==0 and float(r['margin_mV'])>=25)
            self.assertEqual(int(r['pass_screen']),int(good))


if __name__=='__main__':
    unittest.main()
