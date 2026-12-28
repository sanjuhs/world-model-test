import csv
from fractions import Fraction
import math
import struct
import unittest
from reduce import (HERE, DOT_MIN, DOT_MAX, Q, bounds, edge_cases, generated,
                    run, scale_units, shift_rne, trials)


def read(name):
    with (HERE / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


class Reduction(unittest.TestCase):
    def test_extremes_and_all_scales(self):
        products = [a*b for a in range(-8,8) for b in range(-128,128)]
        self.assertEqual((DOT_MIN, DOT_MAX),(64*min(products),64*max(products)))
        for raw in range(0x7c00):
            s = struct.unpack('<e', struct.pack('<H', raw))[0]
            self.assertEqual(scale_units(raw), int(s * 2**24))
        for raw in [0x7c00, 0x7fff, 0x8000, 0xffff]:
            with self.assertRaises(ValueError):
                scale_units(raw)

    def test_width_is_tight(self):
        for b in bounds():
            n = b['terms']
            bits = b['bits_signed']
            self.assertLess(b['max_units'], 1 << (bits - 1))
            self.assertGreaterEqual(b['min_units'], -(1 << (bits - 1)))
            self.assertGreaterEqual(b['max_units'], 1 << (bits - 2))
            self.assertEqual(b['max_units'], n*65536*65504*2**24)
            self.assertEqual(b['min_units'], -n*65024*65504*2**24)
        self.assertEqual([r['bits_signed'] for r in bounds()],[63,65,64,65])

    def test_rounding_and_shift(self):
        for shift in range(7):
            for x in range(-90,91):
                self.assertEqual(shift_rne(x,shift),round(Fraction(x,2**shift)))
        for dim in (4096, 14336, 5120, 13824):
            dots, raw = next(generated(dim, True))
            reference = sum(Fraction(struct.unpack('<e', struct.pack('<H', h))[0])*d
                            for h,d in zip(raw,dots))
            for mode in ('exact65','row_exact','row41','row32','row24','row16','local32','local24'):
                result, exact, _, shift, clips = run(dots,raw,mode)
                self.assertEqual(Fraction(exact,Q),reference)
                self.assertEqual(clips,0)
                terms = len(dots)//8 if mode.startswith('local') else len(dots)
                self.assertLessEqual(abs(result-exact)*2,terms*2**shift)
                if mode in ('exact65','row_exact','row41'):
                    self.assertEqual(result, exact)
            # A large exact power-of-two scale need never require a 6th shift bit.
            result, exact, _, shift, _ = run([65536]*224,[0x7800]*224,'row41')
            self.assertEqual(result,exact)
            self.assertLess(shift,32)

    def test_ring_order(self):
        # Independently add quantized 512-column local partials modulo 2^32.
        for dim in (4096, 14336, 5120, 13824):
            dots, raw = next(generated(dim, False))
            result, _, _, shift, clips = run(dots,raw,'local32')
            parts = [int(d * struct.unpack('<e',struct.pack('<H',r))[0] * 2**24)
                     for d,r in zip(dots,raw)]
            local = [round(Fraction(sum(parts[j:j+8]),2**shift))
                     for j in range(0,len(parts),8)]
            for order in (local, local[::-1], local[1:]+local[:1]):
                value=0
                for x in order:
                    value=((value+x+2**31)%2**32)-2**31
                self.assertEqual(value << shift,result)
            self.assertEqual(clips,0)
        self.assertEqual(1+(8*65536*65504*2**24).bit_length(),60)

    def test_order_and_overflow(self):
        results={(r['pattern'],r['mode']):r for r in edge_cases() if r['width']==14336}
        self.assertEqual(results['cancel','float32']['actual_units'],0)
        self.assertEqual(results['cancel_last','float32']['actual_units'],1)
        self.assertEqual(results['wide','row_exact']['bits'],65)
        self.assertEqual(results['wide','row41']['error_units'],-1)
        self.assertNotEqual(results['prefix_overflow','fixed32_q10']['error_units'],0)
        self.assertEqual(results['prefix_overflow','wrap32_q10']['error_units'],0)
        self.assertNotEqual(results['max','wrap32_q10']['error_units'],0)

    def test_results(self):
        for name,fn in [('bounds',bounds),('trials',trials),('edges',edge_cases)]:
            for a,b in zip(fn(),read(name),strict=True):
                self.assertEqual(a.keys(),b.keys())
                for k,v in a.items():
                    if k=='relative_L2':
                        self.assertTrue(math.isclose(float(v),float(b[k]),rel_tol=1e-9))
                    else:
                        self.assertEqual('' if v is None else str(v),b[k])
                if name=='trials' and a['mode']=='row41':
                    self.assertEqual(a['rows'],a['exact_rows'])


if __name__=='__main__':
    unittest.main()
