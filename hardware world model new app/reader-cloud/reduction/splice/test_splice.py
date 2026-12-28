from collections import Counter
import csv
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def table(file):
    with (HERE/file).open() as f:
        return list(csv.DictReader(f))


class TestSplice(unittest.TestCase):
    def test_integrated_counts(self):
        blocks = table('netlists.csv')
        self.assertEqual(len(blocks),9)
        for rx, count in [('b16',150773), ('hf16-102-24',150755)]:
            keep = [r for r in blocks if r['block'] not in ('hf16-102-24','b16') or r['block']==rx]
            self.assertEqual(sum(int(r['cells'])*int(r['copies']) for r in keep),count)
            self.assertEqual(sum(int(r['gates'])*int(r['copies']) for r in keep),2057)
            for row in keep:
                self.assertRegex(row['sha256'],r'^[0-9a-f]{64}$')

    def test_timing_oracle(self):
        base = {(r['mode'],r['phase'],r['period'],r['trio']):r
                for r in table('../fixed/timing.csv') if r['release']=='0'}
        rows = table('timing.csv')
        self.assertEqual(len(rows),40)
        self.assertEqual(sum(int(r['verified_scalars']) for r in rows),2880)
        for r in rows:
            ref = base[r['mode'],r['phase'],r['period'],r['trio']]
            delta = 0 if r['rx']=='b16' else 1350
            start = min(int(ref[f'lane{i}_ps']) for i in range(9))+delta
            self.assertEqual(start,int(r['first_capture_ps']))
            self.assertEqual(int(r['last_capture_ps']),int(ref['last_capture_ps'])+delta)
            self.assertEqual(int(r['approve_ps']),int(ref['approved_ps'])+delta)
            self.assertGreaterEqual(start-int(r['approve_ps']),143000)
            self.assertTrue(0<int(r['tx_ps'])-int(r['slot0_ps'])<6000)
            self.assertEqual(int(r['first_in_ps']),start+(11+int(r['dwell']))*6000)
            self.assertEqual(int(r['first_in_ps']),int(r['slot0_ps'])+6000*int(r['slot']))
            self.assertEqual(int(r['last_next_ps']),int(r['first_in_ps'])+72*6000)

    def test_service(self):
        records = table('timing.csv')
        self.assertEqual(Counter(r['slot'] for r in records),{'174':4,'175':8,'196':24,'280':4})
        for rx,waits in [('b16',[21,22,21]),('hf16-102-24',[21,21,21])]:
            by_phase = {int(r['phase']):int(r['dwell']) for r in records
                        if r['rx']==rx and r['slot']=='196'}
            self.assertEqual(by_phase,dict(enumerate(waits)))

    def test_containment(self):
        failures = table('faults.csv')
        self.assertEqual(Counter(r['status'] for r in failures),{'abort':6,'oracle_mismatch':1})
        for r in failures:
            if r['status']=='oracle_mismatch':
                self.assertGreater(int(r['rx_data_ps']),2000)
                self.assertEqual(int(r['observed_ps']),45350)
            else:
                t = 25000+2000*int(r['phase'])+2000*(138*int(r['trailer'])-1)
                expected = [15000,19000,17000][int(r['phase'])]+(0 if r['rx']=='b16' else 1350)
                self.assertEqual(int(r['observed_ps'])-t,expected)


if __name__=='__main__':
    unittest.main()
