import unittest
import numpy as np
from .loader import BOS, EOS, PAD, IGNORE, windows, _pad


class LoaderTests(unittest.TestCase):
    def test_boundaries(self):
        for n in [1, 2, 127, 128, 129, 191, 192, 193, 256]:
            ids = np.array([*range(20, 20+n-1), EOS], dtype='<u2')
            pairs = list(windows(ids, 'lm', 128))
            self.assertEqual(pairs[0][0][0], BOS)
            self.assertEqual(len(pairs)==1, n<=128)
            x, y = _pad(pairs)
            self.assertTrue(np.all(y[x == PAD] == IGNORE))
            self.assertTrue(np.array_equal(y[y != IGNORE], ids))
            self.assertTrue(np.array_equal(x[y != IGNORE], np.r_[BOS,ids[:-1]]))
            self.assertLessEqual(x.shape[1], 128)

    def test_no_incomplete_answer(self):
        for mode in ('qa', 'writing'):
            with self.assertRaises(ValueError):
                list(windows(np.array([4, 5, 6, EOS]), mode, 3))
            with self.assertRaises(ValueError):
                list(windows(np.array([4, 5, 6]), mode, 3))
            x, y = _pad([next(windows(np.array([9, 7, EOS]), mode, 3)),
                         next(windows(np.array([8, EOS]), mode, 3))])
            self.assertEqual(x.tolist(), [[BOS,9,7], [BOS,8,PAD]])
            self.assertEqual(y.tolist(), [[9,7,EOS], [8,EOS,IGNORE]])
