import csv
from functools import reduce
from operator import xor
from pathlib import Path
import random
import unittest

from prepare import encode, prefix, spread, RESERVED

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


class TestFixed(unittest.TestCase):
    def test_all_prefixes_and_inverse(self):
        rng = random.Random(42117)
        fields = [4*j for j in range(2,16)]
        clear = ~sum(1<<j for j in fields)
        seen = set()
        for base in range(0,16384,136):
            words = []
            for i in range(136):
                code = (base+i)%16384
                seen.add(code)
                v = rng.getrandbits(128) & clear
                words.append(v | sum(((code>>k)&1)<<j for k,j in enumerate(fields)))
            mask, frame = encode(words)
            for out, orig in zip(frame,words+[reduce(xor, words)]):
                tag = sum(((out>>j)&1)<<k for k,j in enumerate(fields))
                self.assertNotEqual(tag,0x2ca5)
                restored = out
                for k,j in enumerate(fields[:8]):
                    restored ^= ((mask>>k)&1)<<j
                self.assertEqual(orig,restored)
        self.assertEqual(len(seen),16384)

    def test_largest_blacklist_and_trailer(self):
        mask, _ = encode([spread(RESERVED^i) for i in range(136)])
        self.assertEqual(mask,136)
        words = [spread(1),spread(RESERVED^1)]+[0]*134
        self.assertEqual(prefix(reduce(xor,words)),RESERVED)
        mask, encoded = encode(words)
        self.assertEqual(mask,2)
        self.assertNotEqual(prefix(encoded[-1]),RESERVED)
        self.assertRaises(ValueError,encode,[0]*135)
        self.assertRaises(ValueError,encode,[1<<128]+[0]*135)

    def test_traffic(self):
        frames = table('masks.csv')
        self.assertEqual(len(frames),72)
        self.assertEqual({int(r['new_escapes']) for r in frames},{0})
        self.assertEqual(max(int(r['forbidden']) for r in frames),136)
        self.assertEqual(len({r['mask'] for r in frames if r['mode']=='maskwalk'}),12)
        serial = table('serial.csv')
        self.assertEqual(len(serial),13)
        for r in serial:
            self.assertEqual(int(r['window_cycles']),12*int(r['period']))
            self.assertAlmostEqual(float(r['payload_Gbps']),int(r['payload_bits'])/
                                   (2*int(r['window_cycles'])),places=6)

    def test_deadlines(self):
        rows = table('timing.csv')
        self.assertEqual(len(rows),240)
        for r in rows:
            phase = int(r['phase'])
            offset = int(r['release'])
            first = min(int(r[f'lane{i}_ps']) for i in range(9))
            self.assertGreaterEqual(first-int(r['approved_ps']),143000)
            self.assertEqual(int(r['ring_in_slot']),offset or (175,174,175)[phase])
            self.assertEqual(int(r['slip_ps']),0)
            self.assertLessEqual(int(r['skew']),1)
            self.assertEqual(int(r['dwell']),offset-(175,174,175)[phase] if offset else 0)
            self.assertEqual(int(r['tx_last_ps'])-int(r['tx_ps']),826000)
            if int(r['period'])==196:
                self.assertGreaterEqual(int(r['max_dwell'])-int(r['dwell']),8)

    def test_rejection_and_limits(self):
        cases = table('faults.csv')
        self.assertEqual(len(cases),430)
        accepted = [r['case'] for r in cases if int(r['commits'])]
        self.assertEqual(accepted,['clean','same_bit','swap'])
        for row in cases:
            if row['case'] in ('same_bit','swap'):
                self.assertEqual(int(row['changed']),2)
            if row['case']=='both_copies':
                self.assertEqual(int(row['changed']),136)
        aborted = table('containment.csv')
        self.assertEqual(len(aborted),9)
        for r in aborted:
            self.assertEqual(int(r['committed_before_failure']),int(r['frame'])-1)
            self.assertEqual((int(r['pack_words']),int(r['hop_words'])),(0,0))
            self.assertIn(int(r['bridge_abort_ps'])-int(r['trailer_tx_ps']),[15000,17000,19000])


if __name__=='__main__':
    unittest.main()
