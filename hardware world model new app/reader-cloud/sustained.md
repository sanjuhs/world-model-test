# What survives a complete 512-token reply?

[Overview](README.md) · [Current results](continuous.csv) · [Simulation](challenge.py) · [Service sweep](continuous.py) · [Regression tests](test_followup.py)

**Earlier baseline.** See the [revised results](restart.md) for draft state recovery, complete stripes and clock gating. This page preserves the original two-step draft calculation for comparison.

**Start at 100 tokens/s.** Test a 48-group player with 1,536 data wires first. It uses 25% fewer data wires than the 64-group design, with more projected power margin than 52 groups. In the table below, 48 groups clear both 100 tokens/s and 1 W in 4,085 of 4,096 trials. The highest-speed case averages 150.3 tokens/s but exceeds one watt. These projections assume a separately fabricated storage disc and a reusable player can achieve aggressive energy goals. They are not silicon results.

## Continuous decode, no added idle interval

Each row uses two proposals, bursty synthetic rejection, a mean conditional acceptance of 85% on each step, four low-bit issue slots per attention MAC and 70% compute utilization. The starting context is 2,048 and grows throughout the reply. Rates aggregate all output tokens over actual simulated time. The fifth percentile is the rate below which 5% of replies fall. The last column counts complete replies reaching at least 100 tokens/s with **average input strictly below 1 W**, without adding time after completion. Instantaneous power may be higher.

| Dense model | Data wires | Aggregate tokens/s | Fifth percentile | Input W | Replies meeting both / 4,096 |
|---|---:|---:|---:|---:|---:|
| 8B | 1,376 | 104.0 | 96.6 | 0.816 | 3,381 |
| 8B | 1,536 | 115.3 | 107.1 | 0.891 | 4,085 |
| 8B | 1,664 | 124.2 | 115.3 | 0.950 | 4,096 |
| 8B | 1,792 | 133.0 | 123.5 | 1.009 | 0 |
| 8B | 2,048 | 150.3 | 139.6 | 1.125 | 0 |
| 14B | 2,048 | 87.4 | 81.2 | 1.133 | 0 |
| 14B | 3,072 | 127.5 | 118.5 | 1.594 | 0 |

At 1,536 wires, reducing acceptance to 70% drops mean decode to 98.2 tokens/s. Only 1,523 replies then meet both targets. At 95% the mean is 127.9 tokens/s. These are conditional results without an acceptance trace. At 1,664 wires, only 2,013 replies reach **125** tokens/s below 1 W at 85% acceptance. A production target must specify how often it must be met.

### What would get 150 tokens/s below 1 W?

The 2,048-wire design needs **7.49 mJ/token** in the simulation. The budget at 150 tokens/s is **6.67 mJ/token**. At unchanged service rate that means saving about 11% of total energy. Holding all other loads fixed, a 0.125 W input gap corresponds to about 113 mW at the rails. At approximately 58.6 verification passes/s and 24 billion weight MACs/pass, that would require lowering weight computation from 0.20 to about **0.12 pJ/MAC** including scale handling and reduction, or achieving equivalent savings across several functions. This would only close the mean power gap. Just 2,273 of 4,096 replies reach 150 tokens/s even ignoring power. Test timing and energy together before widening the connector.

### How the model changes the optimistic case

1. The [fixed-context threshold](boundary.csv) assumes an all-in draft budget and 1 mW/group for clocked overhead. It estimates 0.975 W at 150 tokens/s with equal 85% acceptance. This is an engineering target.
2. [sequence.py](sequence.py) uses dynamic programming to price the last incomplete verification pass and each prefix length, then checks sampled replies. With the same targets, 43 groups drop from 150.56 to 149.41 tokens/s as the cache grows. [Results](sequence.csv) distinguish rate alone, unpaced success and a comparison that adds paid idle time only until the requested deadline.
3. [challenge.py](challenge.py) includes draft weight reads, separate draft KV, multiple simultaneous issue paths and activation access. With one slot per attention MAC, peak arithmetic and independent rejections, 43 groups average 147.27 tokens/s and 1.032 W. The [five successes](challenge.csv) at 150 tokens/s are all due to averaging over spare time after early completion. The [continuous calculation](continuous.csv) finds zero without that time.
4. Four issue slots per attention MAC lower the same independent case to 128.29 tokens/s. Reducing utilization to 70% lowers it to 104.15. The table uses this more conservative service model and additionally clusters rejections.

### Explicit design targets

The [first sensitivity study](targets.md) separates storage-only ROM, TX, RX, arithmetic and KV. The continuous cases reuse tight per-bit goals, with the following refinements.

- Each 32-wire group has three parallel verification paths, each able to handle 4,096 MACs per 137 cycles at 500 MHz. Effective arithmetic is capped at 3.584 TMAC/s across the player. One or two available paths require three or two issue periods respectively for three positions. Shared streaming pays for one weight read, 137/136 storage overhead and 138/136 wire overhead. A generated comma occupies wire time and needs no ROM read. The 1,600 GB/s bank cap is already effective. A separate 85% service factor applies to the raw link. Clocked overhead starts at 1 mW/group plus 0.3 mW per extra path.
- Weight arithmetic costs 0.20 pJ/MAC and attention costs at least the larger of 0.50 pJ/MAC or the number of issue slots times 0.20 pJ. Attention service and one shared target prefix read overlap. KV is FP16 with 1,024 channels per key or value. The service proxy is a cost and throughput constraint. No FP16 datapath was implemented.
- A 100M W4 drafter uses eight layers of width 768 with 256 KV channels. Two serialized drafts read their weights twice plus the corresponding prefix and append traffic. Its assumed memory bandwidth is 128 GB/s and compute is 512 GMAC/s. Two proposals require 1.132 ms and 0.649 mJ at the initial prefix, up from the earlier 1 ms and 0.40 mJ. A 200M variant uses 12 layers of width 1,024. There are no trained draft weights in this test.
- One activation source read and one 8-bit broadcast per group are priced for each input to the four matrix groups per layer and vocabulary projection. Source and fanout energies are 0.50 and 0.10 pJ/bit respectively, at 64 GB/s source service. Another 0.05 ms and 0.05 mJ cover miscellaneous vector work per pass. Reduction is part of the weight MAC target. Actual wiring, interconnect multicast, normalization and sampling need implementation. The 90% supply assumption is applied once per rail. A separate TX conversion sensitivity uses 60%.
- Seed 5443 is reused across designs for paired comparisons. In the burst test, difficult passes have 10% chance of ending a difficult run, and easy passes have a 2.5% chance of entering it. Thus 20% of passes are difficult in equilibrium. Only first-position acceptance changes by state. At the 85% setting it is 45% or 95%, retaining 85% overall. Second acceptance is conditional on the first success. Synthetic distributions do not establish accuracy, sampling equivalence, or a physical BER.

## 55 nm code review corrections

- Zero-traffic [digital power](idle-eco/README.md) now anchors the low-duty interpolation. A 512-wire 9 tokens/s request previously asserted below the first anchor. Direct replay at 19.125 Gb/s per group agrees with interpolation within 0.064% on each standalone digital block. The 137-cycle base framer is compared at matching wire occupancy. The engine and bridge skip the additional parity slot. The separate checker remains an estimated addition pending integration.
- [Retiming](bridge-eco/README.md) closes the previous isolated bridge failure at three corners. Two blank fast edges after reset release are required. Direct injection earlier lost words in 3 of 15 tests. TX/RX naturally produced three blank edges. The timing screen still fails when widening the RX uncertainty by 30 ps per side.
- The [revised model](system.py) uses six enabled and six prewarmed banks per group and two stacked ×896 headers. A 6 ns nominal bank cycle covers the 5.192 ns slow macro period. The [electrical overlap](overlap/README.md) used four serving banks per group. A six-bank layout and simultaneous full-scale operation are unverified. Switching to wider headers does not fix the shortened read-pulse failures.
- The small design no longer assumes a separate 2 TMAC/s attention processor with 256 GB/s cache service. At eight groups the resource proxy gives 29.90 GMAC/s attention and 32 GB/s KV. The current query attends to itself. At 8k context, the 8B 10 tokens/s case grows from 8 to 13 groups and from 0.884 to 1.427 W with random weights. See [the service sweep](retimed.csv).
- A separate [SI-unit test](test_followup.py) derives pass energy and duration directly from bit counts. [Cloud receipts](cloud/README.md) preserve the first set of tables as well as the revised replay.

**Most valuable next experiment.** Run the intended target and draft on representative prompts, then export per-position acceptance and KV transactions. Measure the drafter separately. A 70% acceptance trace would reject the 48-group 100-token/s design at the current assumed service rate. In parallel, confirm whether the 28 nm read target, the group clock allowance, and the 7 or 12 nm compute target can coexist. No amount of arithmetic verification substitutes for those measurements.
