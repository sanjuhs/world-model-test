"""Precision of a serial sum of W4 x INT8 subtotals with separate binary16 scales."""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
SHAPES = [(8, 4096), (8, 14336), (14, 5120), (14, 13824)]
SEED = 552901
ROWS = 256
Q = 1 << 24
DOT_MAX = 64 * 8 * 128
DOT_MIN = -64 * 8 * 127
MAX_SCALE = 65504
MODES = ('exact65', 'row_exact', 'float32', 'float32_local', 'float32_reverse', 'fixed32_q10', 'wrap32_q10', 'row41', 'row32', 'row24', 'row16', 'local32', 'local24')


def scale_units(raw):
    """Convert the hardware significand and exponent into units of 2^-24."""
    exp, frac = divmod(int(raw), 1024)
    if not 0 <= exp <= 30:
        raise ValueError('invalid scale')
    return frac if exp == 0 else (1024 + frac) << (exp - 1)


def bounds():
    for model, dim in SHAPES:
        n = dim // 64
        top = DOT_MAX * MAX_SCALE * n * Q
        bottom = DOT_MIN * MAX_SCALE * n * Q
        width = 1 + top.bit_length()
        yield dict(model_B=model, width=dim, terms=n, min_units=bottom, max_units=top,
                   bits_signed=width, three_positions_bits=3*width,
                   bits_exp_span5=1+(n * DOT_MAX * 2047 * 32).bit_length())


def shift_rne(x, shift):
    if shift == 0:
        return x
    mag = abs(x)
    base = mag >> shift
    rest = mag - (base << shift)
    half = 1 << (shift-1)
    y = base + int(rest > half or (rest == half and base % 2))
    return -y if x < 0 else y


def row_budget(scales):
    # Frozen offline metadata. Using sum(scales) bounds every prefix even
    # after reordering the terms. All scales are nonnegative.
    maximum = DOT_MAX * sum(scales)
    mask = 0
    for s in scales:
        mask |= s
    shift = (mask & -mask).bit_length() - 1 if mask else 0
    return maximum, shift, 1 + (maximum >> shift).bit_length()


def required_shift(maximum, count, bits):
    """Smallest shift with headroom for up to half a unit per rounded term."""
    shift = max(0, maximum.bit_length() - (bits-1))
    limit = (1 << (bits-1)) - 1
    while maximum + (count << (shift-1) if shift else 0) > (limit << shift):
        shift += 1
    return shift


def run(dots, raw, mode):
    factors = [scale_units(f) for f in raw]
    assert len(dots) == len(factors) and all(DOT_MIN <= x <= DOT_MAX for x in dots)
    terms = [int(x)*s for x, s in zip(dots, factors)]
    exact = sum(terms)
    maximum, offset, width = row_budget(factors)
    clips = 0
    if mode.startswith('float32'):
        # Explicit binary32 conversion of each scaled product, then one rounded
        # addition per hop in the original column order. No pairwise NumPy sum.
        values = np.array(terms, dtype=np.float32)
        if mode != 'float32':
            values = np.add.accumulate(values.reshape(-1, 8), axis=1, dtype=np.float32)[:, -1]
            if mode == 'float32_reverse':
                values = values[::-1]
        actual = int(np.add.accumulate(values, dtype=np.float32)[-1])
        bits, shift = 32, None
    else:
        if mode.startswith('local'):
            # One exact sum per 512-column stripe before loss of low bits.
            terms = [sum(terms[i:i+8]) for i in range(0, len(terms), 8)]
            assert all(-(1<<59) <= t < (1<<59) for t in terms)
        if mode in ('fixed32_q10', 'wrap32_q10'):
            bits, shift = 32, 14
        elif mode == 'exact65':
            bits, shift = 65, 0
        elif mode == 'row_exact':
            bits, shift = width, offset
        else:
            bits = int(mode.removeprefix('row').removeprefix('local'))
            shift = offset if width <= bits else required_shift(maximum, len(terms), bits)
            if mode == 'row41':
                # 29 bits of right shift leave at most 36 significant signed
                # bits even on the largest row. Keep the exact offset in 5 bits.
                shift = min(29, shift)
        lo, hi = -(1 << (bits-1)), (1 << (bits-1)) - 1
        accum = 0
        for x in terms:
            accum += shift_rne(x, shift)
            if accum < lo or accum > hi:
                clips += 1
                if mode == 'wrap32_q10':
                    accum = ((accum-lo) % (1 << bits)) + lo
                else:
                    accum = min(hi, max(lo, accum))
        actual = accum << shift
        if mode not in ('fixed32_q10', 'wrap32_q10'):
            assert not clips
            assert abs(actual-exact)*2 <= len(terms) * (1 << shift)
        if mode in ('row_exact', 'exact65'):
            assert actual == exact
    return actual, exact, bits, shift, clips


def generated(dim, stress):
    # Synthetic clipped, discretized normal inputs. One scale per 64 inputs.
    rng = np.random.default_rng(SEED + dim)
    blocks = dim // 64
    for _ in range(ROWS):
        def draw(sd, a, b):
            x = rng.standard_normal((blocks,64), dtype=np.float32)
            return np.clip(np.rint(x * sd),a,b).astype(np.int32)
        dots = (draw(2.1,-8,7) * draw(34,-128,127)).sum(axis=1).tolist()
        scales = np.exp2(rng.uniform(-8,-3,blocks)).astype(np.float16)
        if stress:
            scales[blocks//2] *= 256
        yield dots, scales.view(np.uint16).tolist()


def adversarial(dim):
    n = dim//64
    yield 'max', [DOT_MAX]*n, [0x7bff]*n
    yield 'wide', [DOT_MAX]*(n-1)+[1], [0x7bff]*(n-1)+[1]
    yield 'min', [DOT_MIN]*n, [0x7bff]*n
    # Products +/- 65024 are attainable with W = -8 and X = -/+127.
    yield 'cancel', [65024,1,-65024]+[0]*(n-3), [0x7bff,1,0x7bff]+[0]*(n-3)
    yield 'cancel_last', [65024,-65024,1]+[0]*(n-3), [0x7bff,0x7bff,1]+[0]*(n-3)
    yield 'prefix_overflow', [65024]*(n//2)+[-65024]*(n//2), [0x7bff]*n


def trials():
    for model,dim in SHAPES:
        for stress in (False,True):
            sample = list(generated(dim, stress))
            for mode in MODES:
                records = [run(dots, raw, mode) for dots, raw in sample]
                actual, exact, bits, shift, clips = zip(*records)
                delta = np.array([a-b for a,b in zip(actual, exact)], dtype=np.float64)
                yield dict(model_B=model,width=dim,seed=SEED+dim,rows=ROWS,
                           pattern='outlier' if stress else 'normal',mode=mode,
                           min_bits=min(bits),max_bits=max(bits),max_shift=max(shift) if shift[0] is not None else '',
                           clipped_rows=sum(c>0 for c in clips),
                           exact_rows=sum(int(d==0) for d in delta),
                           relative_L2=np.linalg.norm(delta)/np.linalg.norm(np.asarray(exact, dtype=np.float64)),
                           max_abs_error=max(abs(delta))/Q)


def edge_cases():
    for model,dim in SHAPES:
        for pattern,dots,raw in adversarial(dim):
            for mode in MODES:
                actual, exact, bits, shift, clips = run(dots, raw, mode)
                yield dict(model_B=model,width=dim,pattern=pattern,mode=mode,bits=bits,
                           shift=shift,clips=clips,exact_units=exact,actual_units=actual,
                           error_units=actual-exact)


if __name__ == '__main__':
    for name, func in [('bounds',bounds),('trials',trials),('edges',edge_cases)]:
        rows=list(func())
        with (HERE/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
