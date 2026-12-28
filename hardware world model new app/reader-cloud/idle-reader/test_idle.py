"""Offline checks of idle-reader CSV against measured pulses and gate control."""
import csv
from pathlib import Path
import unittest

src = Path(__file__).resolve().parent


def read(name):
    with (src/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def key(r):
    return r['build'], r['load_fF'], r['mode'], r['period']


cases = {'h'+r['tag']:r for r in read('cases')}
sampled = {tag for tag,r in cases.items() if r['power']=='1'}
power = {key(r):r for r in read('power')}


class IdleTest(unittest.TestCase):
    def test_matched_control(self):
        reference = [r for r in read('../reduction/phy/drive/power') if r['build']=='hf16-102-24']
        self.assertEqual(len(reference), 10)
        for r in reference:
            row = power[('hbase', *key(r)[1:])]
            for name in ['internal_mW','switching_mW','leakage_mW','total_mW']:
                self.assertAlmostEqual(float(row[name]), float(r[name]), places=6)

    def test_timing(self):
        sta = read('timing')
        self.assertEqual(len(sta), len(cases)*6)
        for r in sta:
            ok = min(float(r[k]) for k in ['setup_ns','hold_ns','worst_guard_input_ns'])>=0 and not int(r['rule_violations'])
            self.assertEqual(int(r['timing_ok']), int(ok))
            self.assertEqual(int(r['fits_920ps']), int(ok and float(r['max_arrival_ns'])<=.920))
        for r in read('icg'):
            self.assertGreater(min(float(r[k]) for k in ['enable_setup_ns','enable_hold_ns']), 0)
        self.assertEqual(len(read('icg')), 3*(len(cases)-1))
        for tag in sampled:
            for load in ('50','100'):
                ok = int(all(int(r['timing_ok']) for r in sta if r['build']==tag and r['load_fF']==load))
                self.assertEqual(ok, int(power[tag,load,'quiet','138']['all_corners_ok']))
        self.assertEqual({r['build'] for r in sta if r['corner']=='ss' and r['load_fF']=='100' and int(r['fits_920ps'])}, {'hbase','hparity8'})

    def test_traffic_energy_and_load(self):
        self.assertEqual(len(power), 10*len(sampled))
        self.assertEqual(len(read('activity')), 5*len(sampled))
        for a in read('activity'):
            tag, m, p = a['build'],a['mode'],a['period']
            cycles = 12*int(p)
            frames = 0 if m=='quiet' else 12
            for k in ['cycles','tx_rises','rx_rises']:
                self.assertEqual(int(a[k]), cycles)
            for k in ['starts','commits']:
                self.assertEqual(int(a[k]), frames)
            bits = frames*136*128
            self.assertEqual(int(a['payload_bits']), bits)
            banks = dict(none=0, both=2, parity=1)[cases[tag]['kind']]
            self.assertEqual(int(a['gated_sinks']), 128*banks)
            if banks:
                self.assertEqual(int(a['rises_per_gate']), 137*frames)
                self.assertEqual(int(a['gates']), 128*banks//int(cases[tag]['group']))
            switching = []
            for load in ('50','100'):
                r = power[tag,load,m,p]
                self.assertEqual(int(r['unannotated']),0)
                total = float(r['total_mW'])
                self.assertAlmostEqual(sum(float(r[k+'_mW']) for k in ['internal','switching','leakage']), total, delta=2e-6)
                switching.append(float(r['switching_mW']))
                if bits:
                    idle = float(power[tag,load,'quiet','138']['total_mW'])
                    self.assertAlmostEqual(float(r['total_pJ_bit']), total*2*cycles/bits)
                    self.assertAlmostEqual(float(r['incremental_pJ_bit']), (total-idle)*2*cycles/bits)
            predicted_W = 0.5*50e-15*1.2**2*int(a['bridge_flips'])/(cycles*2e-9)
            self.assertAlmostEqual((switching[1]-switching[0])*1e-3,predicted_W,delta=4e-9)

    def test_faults(self):
        for tag in sampled:
            rows = [r for r in read('faults') if r['build']==tag]
            self.assertEqual(sum(int(r['trials']) for r in rows),430)
            self.assertEqual(sum(int(r['rejected']) for r in rows),427)
            self.assertEqual({r['pattern'] for r in rows if int(r['accepted'])}, {'clean','same_bit','swap'})


if __name__ == '__main__':
    unittest.main()
