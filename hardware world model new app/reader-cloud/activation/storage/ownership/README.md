# Which activation chunks does a group need?

[Workload](../../price.py) · [Earlier schedule](../address/README.md) · [Per-projection counts](projections.csv) · [Packed descriptors](descriptors.csv) · [Power sensitivity](budget.csv)

**Try one 256 × 128 SRAM per group at 8B and 48 groups.** Selecting the chunks locally cuts macro area from 17.54 to 1.59 mm² across the player. Projected input drops by only 6.87 mW. The one-macro schedule also leaves up to 48 KiB of partial sums open during the down projection. Compare this with three macros per group if reducing that buffering is important.

## Simulated assignment

A chunk contains 512 input columns for 24 output rows. The group reuses the 512 inputs for each of three verification positions. The source broadcasts 96 packed 128-bit words per chunk. All groups see every word but only the owners write their local copies. The full broadcast, source read, two priming cycles and multicast fee remain. No overlapping reads and fills are assumed.

Let R be ceil(output rows / 24), Q be input columns / 512 and G be groups. All four schedules run exactly T = ceil(RQ / G) trios per projection. Each group reads 96 words per trio, even for dummy weights. Partial row blocks need zero weights for unused rows. Suppress the corresponding outputs.

- **Broadcast** keeps all Q chunks. **Cyclic** follows the same row-major schedule but stores only the distinct columns it visits. Group k needs (k + tG) mod Q at trio t. The number resident is min(T, Q / gcd(Q,G)). At 48 groups this gives one chunk for Q = 8 and seven for Q = 28.
- **Columns** lays out work by column, then by row block. Assign group k the consecutive range from floor(kRQ/G) through floor((k+1)RQ/G) exclusive. Each group gets T or T−1 real chunks. Since G ≥ Q, that range spans at most R entries and touches at most two columns. Store each in a 96-word slot. If short, repeat the last slot once with dummy weights.
- **Ring** sorts those same intervals by starting row block, then shorter length, then original index. Each output block's contributors now occupy adjacent groups around a ring. The overlap test passes for every output in the six cases. This ordering is fixed per projection and requires corresponding ROM weight placement. It is a proposed physical layout.

The [descriptor table](descriptors.csv) uses zero-based group and column indices. Copy `col0` to local words 0–95 and `col1` to 96–191 if present. A missing second column is −1. Repeat slot zero until trio `switch_at`, then repeat slot one. A switch of zero means stay on slot zero. For t below `live_trios`, the row block is (row0 + t) mod row_blocks. Later trios are dummy reads. The table stores each projection type once and reuses it across layers.

## What changes at the system level?

| Model and groups | Trios | Cyclic macros/group | Ring macros/group | Ring writes per pass | Tokens/s | Input W before → after |
|---|---:|---:|---:|---:|---:|---:|
| 8B, 48 | 13,635 | 3 | 1 | 668,160 | 108.33 | 0.985 → 0.978 |
| 8B, 56 | 11,692 | 1 | 1 | 693,504 | 123.86 | 1.112 → 1.103 |
| 8B, 64 | 10,226 | 3 | 1 | 866,304 | 138.86 | 1.234 → 1.223 |
| 8B, 72 | 9,090 | 3 | 1 | 965,376 | 153.25 | 1.353 → 1.340 |
| 8B, 84 | 7,805 | 1 | 1 | 1,077,504 | 173.67 | 1.526 → 1.509 |
| 14B, 96 | 11,997 | 4 | 1 | 2,000,640 | 115.54 | 1.734 → 1.712 |

These are sensitivities around [controller/budget.py](../controller/budget.py) with typical 25 °C SRAM. The calculation changes only SRAM writes, enabled leakage and SRAM clock-pin counts, applying 90% conversion once. It keeps the previous split16 controller activity, 20 fF Q load, aggressive mixed-process targets, unmeasured 85% draft acceptance and throughput unchanged. The [full table](budget.csv) includes 85 °C memory. Address generation, conditional writes, reduced mux power and the physical reduction network need separate characterization. Do not add these numbers again to a budget with different controller or SRAM counts.

At 48 groups, the 8B case retains 42,250,240 padded weights, 62,830,080 SRAM reads and 160,512 global fill cycles (0.963072 ms). Writes fall from 7,704,576 to 1,479,168 cyclic or 668,160 ring. Keeping the original schedule with three banks costs just 0.92 mW more than the ring version and leaves only 288 bytes of partials open between trios. At 56 groups, cyclic already fits one macro because both 8 and 28 divide 56.

## Reduction risk

Each valid output row receives Q contributions from distinct groups. If each locally reduces 512 products to one 32-bit partial per position, combining those contributions needs at least (Q−1) × 3 × 4 bytes per row. The assumed accumulator format needs numerical validation. Counting one traversal per edge of a shortest connecting subtree on a bidirectional ring gives G minus the largest cyclic gap between contributors. Ideal immediate merging excludes packet overhead, arbitration, latency, final output placement and retries.

| Case | Logical MB/pass | Unsorted MB × hops/pass | Reordered MB × hops/pass | Reordered aggregate GB × hops/s |
|---|---:|---:|---:|---:|
| 8B, 48 | 167.995 | 825.516 | 167.995 | 7.095 |
| 14B, 96 | 300.326 | 2,408.408 | 300.326 | 13.527 |

Fewer hops do not synchronize arrivals. Counting live output rows from the first contributing trio until the last, the 48-group ring case spans 86 trios and 49,152 bytes of ideal merged state at peak. The 14B ring case reaches 535 trios and 1,846,740 bytes. At 84 groups the 8B ring case reaches 2,987,712 bytes. For that case cyclic already fits one macro and holds at most 288 bytes. The state estimates exclude in-flight transfers and assume immediate reduction into one running sum per position. Actual scheduling may require additional memory or stalls.

The original MAC goal includes reduction. Charge **only incremental** routing energy beyond that allowance. Adding 0.2 pJ/bit-hop to the 48-group case yields 1.040 W with unsorted columns or 0.991 W with reordered intervals. Neither includes a measured fabric. The latter leaves under 10 mW for unpriced work.

Run `python3 -B owners.py` to regenerate all three tables, then `python3 -B -m unittest -v test_owners` with Python 3.10+ and NumPy. [The tests](test_owners.py) decode all 2,100 group descriptors, verify each live chunk exactly once, check ring adjacency and compare trios, global fill, padded weights and reads to the earlier workload. A separate calculation reconstructs power from the event table and clock-pin load.
