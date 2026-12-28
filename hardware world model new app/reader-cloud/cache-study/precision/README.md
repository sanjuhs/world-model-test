# How much can smaller KV entries save?

[Shared-prefix study](../README.md) · [Simulation](precision.py) · [48 cases](precision.csv) · [Tests](test_precision.py)

**Test 8-bit keys and values with scales every 16 channels first.** For a 2,048-position prefix in the 8B geometry, this reduces stored traffic by 43.75%. Compared with using a scale every 64 channels, it gives up only 2.18 mW of projected saving at 100 tokens/s and more than halves the attention output error in the outlier test. The 4-bit alternatives warrant a model-level accuracy check before budgeting their savings.

## What the code tested

Each run evaluates one synthetic attention layer with eight KV heads of width 128 and either 32 or 40 query heads. Three positions share a single traversal of the old prefix. The [online softmax](../tile.py) runs with FP32 arithmetic and 64-position tiles, including incomplete tiles. The three causal appends are written once and used locally in their round-tripped format. The independent reference uses the original FP16 values and computes each query over its entire visible prefix.

The normal inputs are seeded Gaussian tensors. The paired stress case multiplies key channels 0 and 64 by 16 in every KV head and position, including the new entries. The reported error is the Euclidean norm of the difference across all three attention outputs divided by the norm of the FP16 reference. This measures one layer on synthetic inputs. It gives no estimate of perplexity, draft acceptance, full-model accuracy or real hardware power.

| K / V bits | Channels per scale | Stored bits per scalar | 8B Gbit per position | 8B error normal / stress | 14B error normal / stress |
|---|---:|---:|---:|---:|---:|
| FP16 / FP16 | — | 16 | 0.001048576 | <0.001% / <0.001% | <0.001% / <0.001% |
| 8 / 8 | 64 | 8.25 | 0.000540672 | 0.83% / 6.31% | 0.86% / 4.87% |
| 8 / 8 | 16 | 9 | 0.000589824 | 0.67% / 2.71% | 0.67% / 2.58% |
| 4 / 4 | 64 | 4.25 | 0.000278528 | 15.31% / 71.22% | 15.68% / 46.31% |
| 4 / 4 | 16 | 5 | 0.000327680 | 12.18% / 36.26% | 12.53% / 27.39% |
| 8 / 4 | 64 | 6.25 | 0.000409600 | 10.85% / 12.64% | 10.85% / 11.60% |

Storage totals count actual code and scale array bytes per layer, multiplied by 32 layers for 8B and 48 for 14B. Each group uses its own FP16 maximum-magnitude scale, rounded before encoding with a minimum positive scale of 2⁻²⁴. Symmetric signed codes span −127 to 127 or −7 to 7. The 4-bit format packs two signed nibbles per byte. No padding, memory burst overhead or error correction is included. A 2,560-position cache at 9 bits per scalar requires 180 MiB for 8B or 270 MiB for 14B before speculative headroom, draft storage and metadata.

## Dynamic saving before codec and buffering costs

| K / V bits | Channels per scale | 8B mW at 100 / 150 tokens/s | 14B mW at 100 / 150 tokens/s | Break-even extra pJ per KV scalar |
|---|---:|---:|---:|---:|
| 8 / 8 | 64 | 22.50 / 33.75 | 33.75 / 50.62 | 3.875 |
| 8 / 8 | 16 | 20.32 / 30.48 | 30.48 / 45.72 | 3.500 |
| 4 / 4 | 64 | 34.11 / 51.16 | 51.16 / 76.74 | 5.875 |
| 4 / 4 | 16 | 31.93 / 47.90 | 47.90 / 71.84 | 5.500 |
| 8 / 4 | 64 | 28.30 / 42.45 | 42.45 / 63.68 | 4.875 |

Each 2,048-position case assumes one prefix read, three appends and 0.50 pJ per stored bit on the rails. With 85% acceptance for each of two successive proposals, the idealized mean output count is 1 + 0.85 + 0.85² = 2.5725 per verification. For a fixed rate, multiply the saved Gbit per pass by 0.50 pJ/bit and passes per second, then divide by 90% conversion efficiency to obtain input mW. The table conditions on achieving that rate and keeping acceptance unchanged. It excludes prefill, context growth and end effects. The CSV also gives fixed-prefix sensitivities at 129 and 8,192 positions.

The codec budget is the dynamic energy saved per accessed scalar, averaged over reads and writes at the rails. Encoders, decoders, scale movement beyond the counted bytes, routing and any additional buffering must fit inside it for net savings. The budget falls proportionally with cheaper memory. At 0.10 pJ/bit, the 9-bit format allows only 0.70 pJ extra per scalar. Static leakage and service time require separate checks. The next useful experiment would capture target logits and draft acceptance on representative prompts while measuring memory transactions and codec energy.

Run `python3 -B precision.py` and `python3 -B test_precision.py` here with NumPy 2.2.6. The tests check signed packing, ties to even, zero blocks, causal isolation, exact storage counters, numerical error within CPU rounding tolerance, and power deltas derived independently in joules.
