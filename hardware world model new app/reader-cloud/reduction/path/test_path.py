import csv
import unittest
from pathlib import Path
import importlib.util

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('local_path', HERE/'run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class TestPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(HERE/'timing.csv') as f:
            cls.rows = [{k:v if k=='mode' else int(v) for k,v in x.items()}
                        for x in csv.DictReader(f)]

    def test_signed_oracle(self):
        # Construct one nonzero contribution in the final block of the last stripe.
        # Row 7, position 1 uses -8 * -128 * smallest positive subnormal.
        rom = [0]*1632
        x = [0]*512
        rom[(31*17)*3+2] = (1 << (7*16)) | 0x3c00
        rom[-1] = (8 << (7*16+12)) | (7 << 12)
        x[-1] = 128 << 56
        results = list(runner.reference(rom,x))
        self.assertEqual(len(results),288)
        nonzero = {i:r for i,r in enumerate(results) if r}
        self.assertEqual(nonzero,{272: -7*128*(1<<24), 279: 1024})

    def test_causality_and_skew(self):
        self.assertEqual(len(self.rows),396)
        for r in self.rows:
            starts = [r[f'lane{i}_ps'] for i in range(9)]
            self.assertEqual(max(starts)-min(starts),6000*r['skew'])
            self.assertEqual(r['last_capture_ps'],max(starts)+42000)
            self.assertTrue(r['tx_last_ps'] < min(starts) < r['last_capture_ps'] < r['ring_in_ps'])
            self.assertEqual(r['next_in_ps'],r['ring_in_ps']+6000)
            self.assertEqual(r['ring_in_ps'],min(starts)+6000*(11+r['dwell']))
            self.assertLessEqual(r['dwell'],r['max_dwell'])
            self.assertLessEqual(r['skew'],2 if r['mode']=='escapes' else 1)
            if r['release']:
                self.assertEqual(r['ring_in_ps']-r['slot0_ps'],r['release']*6000)

    def test_network_envelope(self):
        for offset, expected in [(0,{0}), (196,{21,22}), (280,{105,106})]:
            paced = [r for r in self.rows if r['period']==196 and r['release']==offset
                     and r['mode'] in ('random','quantized','mixed')]
            self.assertEqual(len(paced),36)
            self.assertEqual({r['dwell'] for r in paced},expected)
            self.assertEqual({r['slip_ps'] for r in paced},{0})
        misses = [r for r in self.rows if r['mode']=='escapes' and r['period']==196]
        self.assertEqual({r['ring_in_slot'] for r in misses},{301,302})
        self.assertEqual({r['slip_ps'] for r in misses},{n*414000 for n in range(4)})

    def test_marker_limit(self):
        for count in range(63,70):
            forced = [r for r in self.rows if r['mode']=='force'+str(count)]
            self.assertEqual({r['escapes'] for r in forced},{count})
            possible = {(r['phase'],r['trio']) for r in forced
                        if r['release']==0 and r['ring_in_slot']<=196}
            actual = {(r['phase'],r['trio']) for r in forced if r['release']==196}
            self.assertEqual(possible,actual)
            self.assertEqual(len(actual),4*min(3,69-count))

    def test_guards(self):
        with open(HERE/'guards.csv') as f:
            self.assertEqual([(int(r['period']),int(r['dwell']),r['result']) for r in csv.DictReader(f)],
                             [(0,55,'accepted'),(0,56,'rejected'),
                              (196,114,'accepted'),(196,115,'rejected')])


if __name__ == '__main__':
    unittest.main()
