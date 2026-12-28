import csv
import math
import unittest

from cache import HERE, capacity, stress, sweep


class CacheTests(unittest.TestCase):
    def test_position_capacity(self):
        self.assertEqual(capacity(8, 2048)['target_peak_bytes'], 2562 * 128 * 1024)
        self.assertEqual(capacity(14, 8192)['target_peak_bytes'], 8706 * 192 * 1024)
        self.assertEqual(capacity(14, 8192)['draft_peak_bytes'], 8705 * 8192)

    def test_paired_one_pass(self):
        # One last token still causes a full verification pass. Additional
        # reads touch the prefix only. A price change also affects appends.
        for model, size in [(8, 131072), (14, 196608)]:
            def single(reads, price):
                return stress(model=model, length=1, g=48, trials=1, folds=4,
                              util=.7, kv_reads=reads, kv_GBs=256, kv_pJ=price)
            one = single(1, .5)
            for reads in (1, 2, 3):
                a, b = single(reads, .5), single(reads, 2.)
                self.assertEqual(a['start_pass_ms'], one['start_pass_ms'])
                self.assertEqual(a['start_pass_ms'], b['start_pass_ms'])
                added_J = (reads - 1) * 2048 * size * 8 * .5e-12 / .90
                delta_J = (reads * 2048 + 3) * size * 8 * 1.5e-12 / .90
                self.assertAlmostEqual(a['start_input_mJ'] - one['start_input_mJ'], added_J * 1000)
                self.assertAlmostEqual(b['start_input_mJ'] - a['start_input_mJ'], delta_J * 1000)

    def test_bandwidth_limited(self):
        # At 128 GB/s all three 8B prefix reads take longer than attention.
        a, b = [stress(g=48, kv_reads=3, kv_GBs=bw, folds=4, util=.7,
                       trials=1, length=1) for bw in (128, 256)]
        transfer_s = (3 * 2048 + 3) * 131072 / 128e9
        attention_s = 4 * 2 * 32 * 4096 * (2049 + 2050 + 2051) / (b['core_GMACs'] * 1e9)
        self.assertAlmostEqual(a['start_pass_ms'] - b['start_pass_ms'],
                               (transfer_s - attention_s) * 1000)

    def test_rebuild(self):
        with (HERE / 'cache.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 192)
        for actual, expected in zip(sweep(), rows, strict=True):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in actual.items():
                if key == 'draft_sync':
                    self.assertEqual(value, expected[key])
                else:
                    self.assertTrue(math.isclose(value, float(expected[key]), rel_tol=1e-9), key)
            self.assertLessEqual(actual['joint_150'], actual['joint_125'])
            self.assertLessEqual(actual['joint_125'], actual['joint_100'])
            self.assertAlmostEqual(actual['aggregate_tps'] * actual['mJ_per_output'],
                                   actual['input_W'] * 1000)

    def test_invalid_inputs(self):
        for change in [dict(kv_GBs=0), dict(kv_reads=4), dict(kv_pJ=-1)]:
            with self.assertRaises(ValueError):
                stress(**change)


if __name__ == '__main__':
    unittest.main()
