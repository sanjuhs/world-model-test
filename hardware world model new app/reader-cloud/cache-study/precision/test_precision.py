import csv
import unittest
import numpy as np
from precision import HERE, Packed, datum, encode, sweep, tiled, unpack


class Precision(unittest.TestCase):
    def test_signed_codes(self):
        # Include both sign transitions, ties to even and an all-zero block.
        x = np.array([[-7, 7, -1, 1, 0, -0.5, 2.5, 3.5], [0] * 8], dtype=np.float16)
        c, s = encode(x, 4, 8)
        self.assertEqual(c.dtype, np.uint8)
        self.assertEqual(s.dtype, np.float16)
        self.assertTrue((s > 0).all())
        self.assertEqual(c[0, 0].tolist(), [0x79, 0x1f, 0x00, 0x42])
        np.testing.assert_array_equal(unpack(c, s), [[-7, 7, -1, 1, 0, 0, 2, 4], [0] * 8])
        c, s = encode(np.array([[-127, 127, 0, -42]], np.float16), 8, 4)
        self.assertEqual(c.dtype, np.int8)
        np.testing.assert_array_equal(unpack(c, s), [[-127, 127, 0, -42]])
        with self.assertRaises(ValueError):
            encode(x, 4, 3)

    def test_causal_consistency(self):
        # Splitting a speculative block must preserve the representation of
        # its committed entries. A future update cannot change earlier outputs.
        q, old, local = datum(8, 3, True)
        for kb, vb in [(8, 8), (8, 4), (4, 4)]:
            mem = Packed(old, local, kb, vb, 64)
            later = Packed(local, old, kb, vb, 64)
            for h in range(8):
                np.testing.assert_array_equal(later.load(h, 0, 3), mem.local[:, h])
            y = tiled(q, mem, mem.local, 2)
            future = local.copy()
            future[1, :, 2] += 100
            mem2 = Packed(old, future, kb, vb, 64)
            z = tiled(q, mem2, mem2.local, 2)
            np.testing.assert_array_equal(y[:, :2], z[:, :2])
            self.assertGreater(np.max(np.abs(y[:, 2] - z[:, 2])), 1.)

    def test_rebuild_and_cost(self):
        with (HERE / 'precision.csv').open() as f:
            saved = list(csv.DictReader(f))
        self.assertEqual(len(saved), 48)
        for row, entry in zip(sweep(), saved, strict=True):
            for k, v in row.items():
                if k in ('relative_L2', 'min_cosine', 'max_abs_error'):
                    self.assertAlmostEqual(float(entry[k]), float(v), delta=2e-5)
                else:
                    self.assertEqual(float(entry[k]), float(v))
            # Per-layer size from separate codes and scale counts.
            width = row['K_bits'] + row['V_bits']
            scale = 0 if row['group'] == 0 else 2048 // row['group'] * 2
            per = width * 1024 // 8 + scale
            layers = 32 if row['model_B'] == 8 else 48
            self.assertEqual(row['prefix_layer_B'], row['prefix'] * per)
            self.assertEqual(row['append_layer_B'], 3 * per)
            self.assertEqual(row['Gbit_position'], per * layers * 8 / 1e9)
            saved_J = (4096 - per) * 8 * layers * (row['prefix'] + 3) * .5e-12
            for rate in (100, 150):
                self.assertAlmostEqual(row[f'saved_input_mW_at_{rate}'],
                                       saved_J * 1000 * rate / 2.5725 / .90)
            if not row['group']:
                self.assertLess(row['max_abs_error'], 5e-5)
            if row['K_outliers'] and row['K_bits'] == 4 and row['group'] == 64:
                self.assertGreater(row['relative_L2'], .40)


if __name__ == '__main__':
    unittest.main()
