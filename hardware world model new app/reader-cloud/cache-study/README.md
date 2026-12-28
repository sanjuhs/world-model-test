# Can three verification positions share one cache read?

[Cache precision and accuracy](precision/README.md) · [Study](../README.md) · [Decode model](../challenge.py) · [Sweep](cache.py) · [192 cases](cache.csv) · [Tests](test_cache.py)

**Losing cache reuse alone can break the 1 W target.** At 48 groups with a 2,048-token prefix, reading the same keys and values three times raises mean projected input from 0.891 W to 1.011 W. The output rate stays at 115.27 tokens/s. Arithmetic still determines attention time at 256 GB/s, so a throughput benchmark alone would miss this failure. At 52 groups, even a second read breaks the budget.

## Corrected draft state

The [serial catch-up model](../restart.md) restores the last missing draft KV when both proposals were accepted. With this correction and the same unpadded workload, one, two and three prefix reads give 0.890, 0.949 and 1.009 W at 113.15 tokens/s for 48 groups. At 52 groups the same cases give 0.949, 1.012 and 1.076 W at 121.72 tokens/s. The results below retain the earlier model for a direct comparison. Select `draft_sync=serial` for the correction or `omitted` for the historical baseline. Neither cache sweep adds projection alignment, which the separate [clock study](../restart.md) prices.

## Replaying the same replies

These are projections using the [continuous design goals](../sustained.md), including the speculative draft model. Each row starts with 2,048 tokens and generates 512 more. The primary comparison assumes 256 GB/s effective player cache bandwidth and 0.5 pJ per bit of target KV traffic. Each power figure averages energy over elapsed time across the same 4,096 synthetic replies. The last column counts replies at or above 100 tokens/s with average input strictly below 1 W, in order of increasing reads.

| Dense model | Groups | Tokens/s with 1 / 2 / 3 reads | Input W with 1 / 2 / 3 reads | Replies meeting both goals |
|---|---:|---:|---:|---:|
| 8B | 48 | 115.27 / 115.27 / 115.27 | 0.891 / 0.951 / 1.011 | 4,085 / 4,085 / 0 |
| 8B | 52 | 124.18 / 124.18 / 124.18 | 0.950 / 1.015 / 1.080 | 4,096 / 0 / 0 |
| 8B | 64 | 150.29 / 150.29 / 150.29 | 1.125 / 1.204 / 1.283 | 0 / 0 / 0 |
| 14B | 96 | 127.53 / 127.53 / 122.67 | 1.594 / 1.694 / 1.738 | 0 / 0 / 0 |

- At 48 groups with three reads, lowering bandwidth to 128 GB/s gives 104.62 tokens/s at 0.938 W. Work takes longer and energy per output increases from 8.77 to 8.97 mJ. Only 3,490 replies reach both goals.
- At 48 groups with one read, changing target KV energy alone to 2 pJ/bit raises input to 1.072 W. No replies pass both tests.
- Starting with 8,192 tokens, even one read at the original 256 GB/s yields only 71.52 tokens/s for 48 groups and 93.37 for 64 groups. The 14B case reaches 77.91. The longer prefix increases both attention work and cache traffic.

## What the player must hold

For each position, two FP16 arrays of 1,024 channels across 32 or 48 layers require 128 or 192 KiB. At the end of a 512-token reply from 2,048, the target cache alone needs 320 MiB for 8B or 480 MiB for 14B. From 8,192 these grow to 1,088 or 1,632 MiB. The draft needs another 8 KiB per position, or 20 and 68 MiB respectively, plus 53.125 MB of weights. The CSV includes space for up to two extra target positions and one extra draft position when a full speculative pass starts with one output left. All sizes exclude metadata, alignment and scratch buffers.

Each pass reads the existing target prefix one to three times and writes three new positions once. The new positions are assumed available locally for causal attention. Two reads represent partial sharing. Query arithmetic stays constant. The target pays for the slower of attention and cache service, requiring overlap. Draft traffic stays unchanged. The sweep holds conditional acceptance at 85% with clustered rejection, four issue slots per attention MAC and 70% utilization. It neither implements the memory nor establishes capacity-dependent leakage, physical routing, acceptance quality or the draft cache update schedule.

**Hardware check.** Stream a tile of K and V once, feeding three query accumulators with independent causal masks. Count bytes at the memory controller including refetches and writes. Check decoded logits against a separate per-query implementation. Measure buffer and multicast energy as well as controller power. At 48 groups each extra prefix read costs about 60 mW of mean input at the assumed 0.5 pJ/bit. That is the maximum useful saving per eliminated read before paying for the reuse hardware.

Run `python3 -B cache.py` and `python3 -B test_cache.py` here. The tests check independent byte counts, one-pass energy deltas, the bandwidth crossover, invalid inputs and all saved rows.

## Numerical test of one shared prefix read

[Online attention](tile.py) · [Per-case counters and errors](tile.csv) · [Regression tests](test_tile.py)

One synthetic layer produced **248,832 attention output components across 18 cases**. The largest absolute difference between shared and independent FP32 outputs was **4.77 × 10⁻⁷** on this run. Both paths used FP16 inputs. At 2,048 prefix positions, the reference loaded 24 MiB of old K and V per layer. The shared path loaded 8 MiB. Both wrote 12 KiB for the three new positions. At 8,192 positions the loads were 96 and 32 MiB respectively.

There are eight KV heads of width 128. Each serves four query heads for the 8B geometry or five for 14B. The shared path streams each old tile once per KV head, updating separate running maxima, normalization sums and weighted values for all three positions. It uses the three new entries locally with a triangular causal mask. The reference instead slices the visible positions and normalizes over the entire sequence for each query. Tests cover an empty prefix, incomplete tiles, uniform scores, peaked scores and a final tile that raises scores from about −181 to +181. Changing the last new value must leave both earlier outputs unchanged.

The counters sum FP16 array payloads at an explicit software interface. For 64 positions the largest payload per KV head is 32 KiB. This excludes temporary FP32 arrays, accumulators, alignment, cache refills and hardware overhead. The experiment establishes numerical reuse on these inputs. Actual memory traffic, energy, latency, full-model logits and draft accuracy still need validation.

Run `python3 -B tile.py` and `python3 -B test_tile.py` in this directory. The tests use an absolute tolerance of 5 × 10⁻⁵ to allow for FP32 reduction order across CPUs.
