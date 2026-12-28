import csv
import unittest
import numpy as np
from tile import Cache, HERE, TOL, inputs, sweep, tiled


class TileTests(unittest.TestCase):
    def test_causal_appends_and_grouping(self):
        # For a zero query each visible position contributes equally.
        q, old, local = inputs(8, 0, 'flat')
        local[1] = np.arange(8)[:, None, None] + np.array([0, 2, 10])[None, :, None]
        actual = tiled(q, Cache(old, local), local, 2)
        for h in range(8):
            for pos, mean in enumerate([0, 1, 4]):
                np.testing.assert_array_equal(actual[h, pos], h + mean)

    def test_no_future_leakage(self):
        q, old, local = inputs(14, 17, 'normal')
        before = tiled(q, Cache(old, local), local, 1)
        local[1, :, 2] = 1000
        after = tiled(q, Cache(old, local), local, 1)
        np.testing.assert_array_equal(before[:, :2], after[:, :2])
        self.assertGreater(np.max(np.abs(before[:, 2] - after[:, 2])), 1.)

    def test_read_each_prefix_position_once(self):
        coverage = np.zeros((8, 131), dtype=int)

        class Tracked(Cache):
            def load(self, head, left, right):
                coverage[head, left:right] += 1
                return super().load(head, left, right)

        q, old, local = inputs(8, 131, 'sharp')
        mem = Tracked(old, local)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            y = tiled(q, mem, local, 64)
        self.assertTrue(np.isfinite(y).all())
        np.testing.assert_array_equal(coverage, 1)
        np.testing.assert_array_equal(mem.data[:, :, 131:], local)
        self.assertEqual(mem.loads, 8 * 3)
        self.assertEqual(mem.largest, 64 * 2 * 128 * 2)

    def test_sweep(self):
        with (HERE / 'tile.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 18)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            for a, saved in zip(sweep(), rows, strict=True):
                for key, val in a.items():
                    if key.endswith('_error'):
                        # Small FP32 reduction differences may depend on CPU SIMD.
                        self.assertTrue(0 <= val <= TOL)
                        self.assertTrue(0 <= float(saved[key]) <= TOL)
                    else:
                        self.assertEqual(str(val), saved[key])
                self.assertEqual(a['shared_read_B'], 4096 * a['prefix'])
                self.assertEqual(a['reference_read_B'], 3 * a['shared_read_B'])
                self.assertEqual(a['reference_write_B'], 12288)
                self.assertEqual(a['shared_write_B'], 12288)
                self.assertEqual(a['output_values'], 3 * a['query_heads'] * 128)


if __name__ == '__main__':
    unittest.main()
