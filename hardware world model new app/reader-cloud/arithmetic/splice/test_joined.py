"""Offline comparison against the validated fixed-frame and tap16 references."""
import csv,unittest
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
REFERENCE=HERE.parents[1]/'reduction'/'splice'


def records(name,folder=HERE):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))


class Splice(unittest.TestCase):
    def test_only_engine_changed(self):
        orig=records('netlists.csv',REFERENCE)
        hashes=set()
        for name in ('netlists.csv','wide_netlists.csv'):
            actual=records(name)
            self.assertEqual([r for r in actual if r['block']!='engine'],
                             [r for r in orig if r['block']!='engine'])
            new,=[r for r in actual if r['block']=='engine']
            self.assertEqual((new['copies'],new['gates'],new['cells']),('9','88','7777'))
            self.assertRegex(new['sha256'],r'^[0-9a-f]{64}$')
            hashes.add(new['sha256'])
            for rx,cells in [('b16',113621),('hf16-102-24',113603)]:
                selected=[r for r in actual if r['block'] not in ('hf16-102-24','b16') or r['block']==rx]
                self.assertEqual(sum(int(r['cells'])*int(r['copies']) for r in selected),cells)
                self.assertEqual(sum(int(r['gates'])*int(r['copies']) for r in selected),1778)
        self.assertEqual(len(hashes),2)

    def test_equivalence(self):
        for name in ('timing.csv','faults.csv'):
            self.assertEqual((HERE/name).read_bytes(),(REFERENCE/name).read_bytes())
        rows=records('timing.csv')
        self.assertEqual(sum(int(r['verified_scalars']) for r in rows),2880)
        self.assertEqual(Counter(r['slot'] for r in rows),{'174':4,'175':8,'196':24,'280':4})
        self.assertEqual(Counter(r['status'] for r in records('faults.csv')),{'abort':6,'oracle_mismatch':1})
        for r in rows:
            start=int(r['first_capture_ps'])+(11+int(r['dwell']))*6000
            self.assertEqual(int(r['first_in_ps']),start)
            self.assertEqual(int(r['last_next_ps']),start+72*6000)
            self.assertGreaterEqual(int(r['first_capture_ps'])-int(r['approve_ps']),143000)

    def test_functional_only(self):
        examples={int(r['bridge_ps']) for r in records('timing.csv')}
        chain=records('chain.csv',HERE.parent/'tree')
        status={(r['variant'],int(1000*float(r['rx_latest_ns']))):int(r['passed'])
                for r in chain if r['corner']=='ss'}
        self.assertTrue({1500,1750}<=examples)
        self.assertEqual(status['final',1500],0)
        self.assertEqual(status['wide',1500],1)
        self.assertEqual(status['wide',1750],0)


if __name__=='__main__':
    unittest.main()
