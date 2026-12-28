"""Offline activity, controller and timing checks."""
from pathlib import Path
import csv
import unittest

src=Path(__file__).resolve().parent


def read(label):
    with (src/(label+'.csv')).open() as f:
        return list(csv.DictReader(f))


class Gear(unittest.TestCase):
    def test_trace(self):
        rows=read('activity')
        self.assertEqual(len(rows),21)
        for r in rows:
            n=int(r['words'])
            self.assertEqual(int(r['clk_rises']),int(r['period'])*3*32)
            self.assertEqual(n,0 if r['mode']=='quiet' else 828)
            self.assertEqual(int(r['held_rises']),60*n)
            self.assertEqual(int(r['clock_gates'])*int(r['build'][1:]),60)
            self.assertEqual(int(r['raw_bits']),n*64)
            self.assertEqual(int(r['payload_bits'])*138,n*64*136)
        for m in ('random','quantized','quiet'):
            for p in ('138','163','196'):
                flips={int(r['output_flips']) for r in rows if r['period']==p and r['mode']==m}
                self.assertLessEqual(len(flips),1)
        checks=read('stress')
        self.assertEqual(len(checks),4)
        self.assertEqual({int(r['serial_checks']) for r in checks},{2521})

    def test_power(self):
        p=read('power')
        self.assertEqual(len(p),63)
        for r in p:
            total=float(r['total_mW'])
            self.assertAlmostEqual(total,sum(float(r[k+'_mW']) for k in ['leakage','switching','internal']),places=6)
            idle,=[float(v['total_mW']) for v in p if v['mode']=='quiet' and
                   v['build']==r['build'] and v['corner']==r['corner']]
            if r['mode']!='quiet':
                dyn=(total-idle)*int(r['cycles'])*2
                self.assertAlmostEqual(dyn/int(r['raw_bits']),float(r['incremental_pJ_raw_bit']))
                self.assertAlmostEqual(dyn/int(r['payload_bits']),float(r['incremental_pJ_bit']))
        captured=read('capture')
        self.assertEqual(len(captured),21)
        for r in captured:
            quiet,=[float(v['total_mW']) for v in captured if v['build']==r['build'] and v['mode']=='quiet']
            if r['mode']!='quiet':
                dynamic=(float(r['total_mW'])-quiet)*int(r['period'])*3*32*2
                self.assertAlmostEqual(dynamic/828,float(r['additional_pJ_per_60']))
                self.assertAlmostEqual(dynamic/828*64/60,float(r['scaled_pJ_per_64']))

    def test_timing(self):
        self.assertEqual(len(read('timing')),27)
        for r in read('timing'):
            ok=min(float(r[k]) for k in ['setup_ns','hold_ns','enable_worst_ns'])>=0 and not int(r['violations'])
            self.assertEqual(int(r['timing_ok']),int(ok))
            if r['load_fF']=='5' and r['build']=='g15':
                self.assertTrue(ok)
        for port in read('ports'):
            if port['build']=='g15' and port['load_fF']=='5' and port['port']!='take':
                self.assertLessEqual(float(port['late_ns']),.950)
        rows=read('inputs')
        self.assertEqual(len(rows),108)
        def pair(r):
            return tuple(r[k] for k in ('build','corner','min_ns','slew_max_ns'))
        earlier={pair(r):r for r in rows if r['cycles']=='1'}
        for r in rows:
            self.assertAlmostEqual(float(r['latest_data_ns']),float(r['max_ns'])+float(r['data_setup_ns']))
            if r['build']=='g15':
                self.assertEqual(r['timing_ok'],'1')
            if r['cycles']=='15':
                # Fourteen additional 2ns periods on data only.
                self.assertAlmostEqual(float(r['latest_data_ns'])-float(earlier[pair(r)]['latest_data_ns']),28,delta=.00001)
        self.assertEqual(len(read('pins')),576)


if __name__=='__main__':
    unittest.main()
