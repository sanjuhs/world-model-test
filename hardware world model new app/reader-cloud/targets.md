# What would have to change for 100–150 tokens/s?

[Study](README.md) · [Model](split.py) · [Energy objectives](goals.csv) · [All configurations](split.csv) · [Draft sweep](speculation.csv) · [Fixed-wire cases](boundary.csv)

**Read this as an optimistic first screen.** The [full response tests](sustained.md) charge draft memory and execution, additional arithmetic, context growth and control. Use those for the current dense estimate.

## Keep the expensive functions in the player

A storage-only cartridge has mask ROM, addressing, sense amplifiers, timing, drive and sleep control. Its model is fixed during manufacture. The reusable player holds the receiver, arithmetic, activation memory, KV cache and any drafter. Changing the player process has no automatic effect on cartridge energy or the capacitance between them.

For an 8B or 14B model, four-bit weights plus one FP16 scale per 64 parameters need 4.25 or 7.4375 GB. The parity trailer adds 1/136, taking storage to 4.28125 or 7.4921875 GB. Applying the conventional ROM densities from [TOM Table II](https://arxiv.org/pdf/2602.20662#page=9) gives the following simple area test. MB is interpreted as decimal. These numbers exclude control, yield loss, dicing, redundancy and routing.

| Capacity with parity | 28 nm at 1.308 MB/mm² | 7 nm at 4.30 MB/mm² |
|---|---:|---:|
| 8B | 3,273 mm² | 996 mm² |
| 14B | 5,728 mm² | 1,742 mm² |

The 14B case alone uses about half the complete face of a 120 mm disc at 28 nm. There is no basis here for calling the assembled disc cheap. 14 nm density and the relative cost and energy of 7 and 12 nm players remain open. Compare the [storage options and cost assumptions](../reader-14b/README.md). Public density is insufficient for a speed or energy estimate. No node multiplier is applied.

## Required energy and throughput

The comparison asks whether either a **7 nm or 12 nm player** and **28 nm storage** could satisfy the same interface contract. Each entry below is an explicit design objective to check against those implementations. No process models for those nodes ran. The profiles are simultaneous assumptions without probabilities.

| Energy or latency target | Tight | Relaxed | Stress |
|---|---:|---:|---:|
| Disc ROM including distribution and wake, pJ/stored bit read | 0.07 | 0.15 | 0.30 |
| Disc TX, pJ/wire bit | 0.03 | 0.06 | 0.085 |
| Player RX, pJ/wire bit | 0.03 | 0.06 | 0.085 |
| Framing and check, both ends, pJ/wire bit | 0.02 | 0.04 | 0.06 |
| Scaled weight MAC including handoff and reduction, pJ | 0.20 | 0.50 | 1.00 |
| KV access, pJ/bit | 0.50 | 2.00 | 4.00 |
| Attention, pJ/MAC | 0.50 | 1.00 | 2.00 |
| Clock and idle, both ends, mW/group | 1 | 2.5 | 4.6 |
| ROM static, nW/KiB | 5 | 12 | 25 |
| Other player and system, mW | 100 | 160 | 200 |
| Draft work per proposal, mJ and ms | 0.2 and 0.5 | 0.6 and 1 | 1.2 and 1.5 |

All costs are at the rails. Each proposed token must pay for its entire draft model, memory and KV within the allowance. The player must distribute each streamed weight to up to three verification positions in one pass. A 100M draft at 4.25 bits/weight streaming once in 0.5 ms would itself need 106.25 GB/s. Spending the full 0.2 mJ just on its weight movement would allow only 0.471 pJ/bit, leaving nothing for draft arithmetic. A local drafter needs its own bandwidth or proven concurrency. The implementation of that model is open.

[The simulation](split.py) sizes groups for expected traffic, including 136/138 framing and 85% utilization. Effective ROM service is capped at 1,600 GB/s including the stored trailer. Effective arithmetic is 70% of 5.12 TMAC/s. Within a layer the slower of streaming and arithmetic sets service time. Serial work includes drafting, 2 µs per projection boundary and the slower of KV at 256 GB/s or attention at the same arithmetic rate. A full prefix read can serve all three queries in the default model. Context is 2,048 FP16 KV positions with 1,024 channels each for K and V, 32 layers at width 4,096 or 48 at 5,120. Full prefix rereads, 8k context and different precisions are stress cases. All figures exclude prefill. No training, accuracy or runtime benchmark was run.

| Model and strategy | Requested tok/s | Data wires at tight goals | Tight W | Relaxed W |
|---|---:|---:|---:|---:|
| Dense 8B | 100 | 2,336 | 1.115 | 2.602 |
| Dense 8B | 150 | 3,808 | 1.617 | 3.813 |
| Dense 8B, two drafts at 70% | 100 | 1,056 | 0.792 | 1.841 |
| Dense 8B, two drafts at 70% | 150 | 1,664 | 1.124 | 2.657 |
| Dense 14B | 100 | 4,448 | 1.855 | 4.340 |
| Dense 14B | 150 | 7,552 | 2.737 | 6.448 |
| 8B total, 2B active, no draft | 150 | 960 | 0.673 | 1.733 |
| 14B total, 2B active, no draft | 150 | 1,088 | 0.824 | 2.223 |
| 8B total, 2B active, two drafts at 70%, 80% route copying | 150 | 512 | 0.538 | 1.304 |
| 14B total, 2B active, same reuse | 150 | 576 | 0.655 | 1.625 |

Each profile sizes its own group count. Required watts are computed even for an infeasible requested rate, so always read the `feasible_rate` flag. For example, dense 14B with two 70% drafts tops out at 149.18 tokens/s in the tight case at maximum modeled bandwidth. The ceilings for movement, MAC and KV hold every other cost fixed. A negative ceiling means the other costs already exceed 0.90 W at the rails.

## Falsification test for dense 8B

[boundary.py](boundary.py) holds hardware fixed at 43 groups, 1,376 data wires for this example. Two proposed tokens are followed by one target continuation. All three positions cost compute regardless of rejection. The expected emitted count is 1 + p₁ + p₁p₂. With equal 85% conditional acceptance this is 2.5725 tokens. Each pass takes 17.057 ms and consumes 12.239 mJ incremental energy plus continuous 163.905 mW at the rails. At 150 tokens/s the result is (0.163905 + 0.012239 × 150 / 2.5725) / 0.9 ≈ **0.975 W input**. At full rate the design would run at 150.82 tokens/s and draw 0.979 W. This calculation depends on the unproven tight targets above.

| Change from the 85% case | Input required at 150 tok/s | Ceiling under both constraints |
|---|---:|---:|
| None | 0.975 W | 150.82 tok/s |
| Second proposal accepted 65% | 1.031 W | 140.85 tok/s |
| Both accepted 70% | 1.114 W | 128.39 tok/s |
| Three full prefix reads | 1.114 W | 131.62 tok/s |
| 8,192-token prefix | 1.340 W | 105.93 tok/s |
| Draft time doubles | 0.975 W | 142.47 tok/s |
| Draft energy triples | 1.027 W | 145.23 tok/s |
| Use 55 nm typical full-duty movement costs | 1.616 W | 52.44 tok/s |

The last row uses the 55 nm macro event and activity increments above clocked idle. The assumed group fee is replaced by the simulated idle array, idle digital endpoints and checker, the forwarded clock and 4 mW of combined phase control per group. The other targets, including compute with handoff, stay fixed. This is a sensitivity with no integrated timing guarantee. Only 22.5 mW rail headroom and 93 µs of pass time separate the nominal case from failure.

## Why the sparse case is a different design

The top-1 example allocates 0.5B shared weights and five or nine disjoint 1.5B expert sets. A query activates 2B per token. For three positions routing independently across five experts the expected distinct count at each layer is 5 × (1 − (4/5)³) = 2.44. One pass thus reads 4.16B weights. Dividing by 2.19 outputs at 70% acceptance gives 1.900B weights per output. For nine experts it rises to 2.063B, **more** than the no-draft case. A 2.19× reduction would have assumed perfect expert reuse.

[The routing experiment](routing.csv) replays 4,096 passes in each of twelve scenarios. Every additional position either copies the first expert with probability ρ or picks uniformly. The largest relative difference from exact enumeration is 1.24% after rounding up. The [draft-cost sweep](speculation.csv) varies acceptance, copy probability, prefix sharing and per-draft cost. These are synthetic routes with equal-sized experts and perfect balancing. An 80% copy probability, a 2B-active model, narrower KV or two-bit weights all require new quality and traffic evidence. None establishes the behavior of a dense 8B or 14B checkpoint.
