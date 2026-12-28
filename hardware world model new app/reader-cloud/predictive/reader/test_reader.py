"""Offline checks of the physical, clock, diagnostic and normalized cost tables."""
import unittest
from collections import Counter
from extract import HERE,read,PAYLOAD
from summary import loads,pairs


def table(name,**query):
    return [row for row in read(HERE/(name+'.csv')) if all(row[k]==str(v) for k,v in query.items())]


class Reader(unittest.TestCase):
    def test_layouts(self):
        net=table('netlists')
        self.assertEqual(len(net),5)
        self.assertEqual(len(set(r['gates_sha256'] for r in net)),5)
        sta=table('timing')
        self.assertEqual(len(sta),66)
        for r in sta:
            ok=not (r['build']=='tx' and int(r['load_fF'])>=20)
            self.assertEqual(all(int(x['wide_boundary_ok']) for x in sta
                                 if x['load_fF']==r['load_fF'] and x['build']==r['build']),ok)
            if ok:
                self.assertGreater(min(float(r[k]) for k in ('setup_ps','hold_ps')),0)
                self.assertEqual(int(r['rule_violations']),0)
            if r['min_enable_margin_ps']:
                self.assertGreater(float(r['min_enable_margin_ps']),0)

    def test_bridge(self):
        self.assertEqual(len(table('bridge')),9)
        for r in table('bridge'):
            self.assertEqual(int(r['passed']),int(int(r['max_slew_ps'])<=300))
        self.assertEqual(len(table('loads')),48)
        for r,expected in zip(table('loads'),loads(),strict=True):
            self.assertGreater(float(r['remaining_fF']),0)
            self.assertAlmostEqual(float(r['remaining_fF']),expected['remaining_fF'],places=6)
        self.assertEqual(len(table('inputs')),42)
        for r in table('inputs'):
            self.assertEqual(int(r['pins']),128 if r['signal']=='in_data' else 32)
        self.assertEqual(len(table('guard')),225)
        self.assertEqual(len(table('guard',passed=0)),1)
        self.assertEqual(len(table('guard',build='both',passed=1)),75)

    def test_faults_and_payments(self):
        failures=table('faults')
        self.assertEqual(len(failures),430)
        self.assertEqual({r['mode'] for r in failures if int(r['commits'])},
                         {'clean','same_bit','swap'})
        self.assertEqual(Counter(r['mode'] for r in failures)['payload'],128)
        self.assertEqual(len(table('audit')),24)
        for r in table('audit'):
            quiet=r['mode']=='quiet'
            self.assertEqual(int(r['payload_bits']),0 if quiet else 136*12*128)
            self.assertEqual(int(r['starts']),0 if quiet else 12)
            self.assertEqual(int(r['commits']),0 if quiet else 12)
            self.assertEqual(int(r['checked_words']),1632 if quiet else 3264)
            self.assertEqual(int(r['tx_rises']),int(r['period'])*12)
            self.assertEqual(r['tx_rises'],r['rx_rises'])

    def test_capacitive_energy(self):
        events=table('activity')
        self.assertEqual(len(events),30)
        for row in events:
            cases=table('power',**{k:row[k] for k in ('build','mode','period')})
            power={int(r['load_fF']):float(r['switching_mW']) for r in cases}
            expected=.5*.7**2*.025*int(row['output_flips'])/(2*int(row['cycles']))
            self.assertAlmostEqual(power[45]-power[20],expected,delta=.000002)
            per=0 if row['mode']=='quiet' else 137*12
            self.assertEqual(int(row['gated_ff_rises']),int(row['gates'])*16*per)

    def test_power(self):
        power=table('power')
        self.assertEqual(len(power),132)
        for r in power:
            p=float(r['total_mW'])
            self.assertAlmostEqual(p,sum(float(r[k+'_mW']) for k in ('internal','switching','leakage')),places=5)
            self.assertEqual(r['unannotated'],'0')
            if r['mode']=='quiet':
                continue
            idle,=table('power',mode='quiet',**{k:r[k] for k in ('build','period','load_fF')})
            self.assertAlmostEqual(float(r['total_pJ_bit']),p*int(r['cycles'])*2/PAYLOAD,places=8)
            self.assertAlmostEqual(float(r['incremental_pJ_bit']),
                                   (p-float(idle['total_mW']))*int(r['cycles'])*2/PAYLOAD,places=8)
        for r,expected in zip(table('pairs'),pairs(),strict=True):
            self.assertAlmostEqual(float(r['total_mW']),expected['total_mW'],places=7)
            if r['mode']!='quiet':
                self.assertAlmostEqual(float(r['full_pJ_bit']),float(r['total_mW'])/float(r['payload_Gbps']),places=8)


if __name__=='__main__':
    unittest.main()
