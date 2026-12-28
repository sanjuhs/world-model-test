# What precision must a reduction packet carry?

[Stream format](../../stream/stream.v) · [Ring schedule](../network.py) · [Code](reduce.py) · [Exact bounds](bounds.csv) · [Trials](trials.csv) · [Stress cases](edges.csv) · [Tests](test_reduce.py)

**Use 65 signed payload bits per scalar for unrestricted exact reduction.** To shrink the link, check the frozen scale table offline and assign one shared binary shift per output row. A 41-bit link was exact on all 2,048 synthetic rows, including the scale outliers. A legal adversarial row still required 65 bits. A production design must provide fallback service for such rows or reject an incompatible cartridge. A 32-bit ring can instead round the local partial sums before sending them, subject to model-quality tests.

## Exact widths

The signed W4 × INT8 product ranges from −1,016 to +1,024. A 64-input dot ranges from −65,024 to +65,536. The stream sends a signed integer times 2^(exponent − 25). Shift the integer left by exponent minus one to express every partial in units of 2⁻²⁴, including subnormal weights. Nonnegative finite FP16 scales reach 65,504. For N blocks, the maximum is N × 65,536 × 65,504 × 2²⁴ integer units. Its binary length plus a sign bit covers every prefix and summation order.

| Geometry | Columns | 64-input blocks | Exact signed bits | Bits if exponent span ≤5 |
|---|---:|---:|---:|---:|
| Local contribution | 512 | 8 | 60 | 36 |
| 8B hidden | 4,096 | 64 | 63 | 39 |
| 8B down | 14,336 | 224 | 65 | 41 |
| 14B hidden | 5,120 | 80 | 64 | 40 |
| 14B down | 13,824 | 216 | 65 | 41 |

For the last column, subtract the smallest nonzero effective exponent within a row. Each scale then fits into an 11-bit significand shifted by at most five places. More generally, compute the common trailing zero count of all nonzero scale integers. Shift every term right by this amount, capped at 29 for the 41-bit format. Check that the sum of the shifted scales times 65,536 fits the positive range. Store the shift in five bits of row metadata and make it available to every contributor. No query-dependent choice is needed.

The [hop](../hop/hop.v) carries one scalar at a time with 14 additional tag and control bits. Payloads of 65, 41 and 32 bits therefore require 79, 55 and 46 signals respectively, excluding clock and external enables. One 24-row, three-position buffer requires 585, 369 or 288 payload bytes. These are bit counts, with no SRAM alignment, shift distribution, conversion or timing cost included.

## Measured numerical differences

Relative L2 is the norm of output error divided by the exact output norm over 256 synthetic rows per column count and pattern. FP32 rounds every term and every addition. The local variants combine eight terms per 512-column stripe, then merge stripe sums in column order. Local integer variants form an exact signed 60-bit subtotal before rounding once per stripe to the shared row shift. Signed integer terms use nearest-even rounding. To prevent overflow the offline bound includes half a unit of rounding allowance for each contribution. The shift can require six metadata bits for narrow formats.

| Arithmetic | 8B down | 8B down with outlier | 14B down |
|---|---:|---:|---:|
| Serial FP32 | 2.27e−7 | 2.74e−7 | 2.06e−7 |
| Local FP32 then FP32 merges | 9.32e−8 | 8.92e−8 | 1.02e−7 |
| Signed 32, fixed 10 fractional bits | 1.02e−5 | 6.10e−7 | 1.15e−5 |
| 41-bit row shift | 0 | 0 | 0 |
| 32-bit row shift per 64 inputs | 3.26e−6 | 5.52e−7 | 3.60e−6 |
| 32-bit row shift per 512 inputs | 1.28e−6 | 1.75e−7 | 1.36e−6 |
| 24-bit row shift per 512 inputs | 3.06e−4 | 4.32e−5 | 3.19e−4 |

Weights and activations are rounded, clipped Gaussian samples with standard deviations 2.1 and 34. Scales are log-uniform from 2⁻⁸ to 2⁻³ before FP16 rounding. The paired stress case multiplies the middle scale by 256. Relative error can fall when that term dominates the norm, even as absolute error grows. For example, the largest 8B local32 error rises from 0.00223 to 0.00581 before activation scaling.

**Failure cases.** At 14,336 columns, insert a single 2⁻²⁴ residual between opposite full-scale contributions. Serial FP32 drops the residual, but putting it last preserves it. With 112 large positives followed by 112 negatives of equal magnitude, the true sum is zero and serial FP32 returns −16,384. The saturating fixed-point version returns −2,097,152. Modulo addition recovers zero there, yet wraps to zero on the all-positive maximum too. In the wide case, 223 maximum contributions followed by a unit residual force an odd 65-bit signed result. The 41-bit version loses one quantum.

These CPU checks concern the arithmetic before activation scaling, bias and output rounding. They assume a common activation scale across the reduced row. They do not validate trained-model quality, acceptance, throughput, silicon timing or power. Repeat with `python3 -B reduce.py` and `python3 -B test_reduce.py` here using Python 3.12 and NumPy 2.2.6. The tests include all 31,744 valid scale encodings, independent rational arithmetic, reversed and rotated modular merges, and replay of the saved tables.
