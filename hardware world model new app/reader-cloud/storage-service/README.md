# Feeding 2 ns frames from 55 nm storage-only ROM

[Byte replay](replay.csv) · [Issue traces](trace.csv) · [ROM limits](limits.csv) · [Timing](timing.csv) · [Capacity](capacity.csv) · [Energy](energy.csv) · [Wake starts](wakes.csv) · [Prefetch](startup.csv)

**Use three alternating pairs of 64-bit banks per 32-lane group for a 2 ns issue grid.** Two pairs meet the typical cycle limit but fail at slow process. The modeled 8B, 56-group, 138-cycle case needs 336 active macros and up to another 336 warming. Its 55 nm ROM subtotal is **301 mW at the rails**, or 1.970 mJ per accepted token. Substituting this cost into the [predictive player scenario](../cadence/README.md) gives **1.582 W input at 152.95 tokens/s** before several unpriced interface costs. This is conditional arithmetic from a simulated schedule and small-macro proxies. It establishes neither supply integrity nor a working disc.

## Clock and byte schedule

The [TX](../reduction/fixed/reader.v) takes a mask on the first beat. It then accepts 136 pre-encoded payload words and one encoded XOR trailer. The comma and complemented mask copy are regenerated in transport. A 4,096-weight frame stores 2,048 weight bytes, 128 scale bytes, 16 trailer bytes and one mask byte. It occupies 2,193 bytes in dense packing and transmits 2,208. The [cadence](../cadence/passes.csv) sends three consecutive frames followed by 0, 75 or 174 unused fast slots at periods 138, 163 or 196. Gaps reduce average bandwidth. The contiguous 414-slot train keeps the same peak demand.

- Read a 16-byte line once, from the two banks of pair `line % 3`. The local row is `(line // 3) % 2048`. Every 6,144 lines advance to another six-bank set. All groups can share this deterministic counter sequence. Only memory addressing, buffering, alignment and output logic are needed on the disc.
- Fetch the next line when the next logical beat first needs a byte outside the current prefix, shifted **five 2 ns ticks earlier**. Stage it after three ticks. This gives an alignment cycle before the marker must already present its first payload word. Keep that word stable through the subsequent accept. A 48-byte queue covers the 47-byte peak in the replay. Retain the remaining 0–15 bytes across gaps and projection boundaries. No separate mask bank or speculative model read is necessary.
- A simpler alternative puts the mask in its own 16-byte line, with 15 unused bytes. Every beat now reads one line. It needs a 32-byte queue, eliminates the shifting offset and costs 29.46 MB more storage, 41.23 mm² more raw macro area and 2.01 mW more projected ROM rail power in the 56-group case. The aligner's area and energy are unknown, so aligned storage is worth testing before building the compactor.

[The executable replay](schedule.py) exercises 153 synthetic frames per case with varying masks, including all 16 byte offsets and multiple bank changes. It verifies each marker, first-word hold and every body byte. Consecutive lines occupy distinct increasing slots. With K pairs, a pair therefore sees at least 2K ns between reads. The cycle screen treats read spacing distinctly from data latency.

| 55 nm corner | Required cycle ns | Max clock-to-Q ns | 4 ns cycle margin ns | 6 ns cycle margin ns |
|---|---:|---:|---:|---:|
| Typical 1.2 V, 25 °C | 2.1907 | 1.7969 | +1.8093 | +3.8093 |
| Typical 1.2 V, 85 °C | 2.3249 | 1.8720 | +1.6751 | +3.6751 |
| Slow 1.08 V, 125 °C | 5.1919 | 4.0603 | −1.1919 | +0.8081 |

The slow/hot default array misses a 4 ns capture by 60.3 ps and leaves 1.9397 ns before a 6 ns register. At a 3 ns half-cycle, the largest 1.3242 ns pulse-width requirement and 1.4189 ns address setup fit an ideal pulsed clock and falling-edge address change. Tables span 8–400 ps input slews and 5–300 fF Q loads. The worst table output transition is 419.3 ps. Real staging, mux selection, setup/hold at a concurrent next read, pin loads, clock skew and post-wake correctness remain unverified. No controller layout or new transistor simulation is included.

## Model capacity and energy

These rows use dense packing, ordered assignment, 32-cycle guard, parallel sinks, P=138 and one 10 pF island per macro. Raw macro area includes layout padding, dummy weight slots, metadata, trailer, mask and rounding to full six-bank sets for every group. The 120 mm disc offers 11,310 mm² before a hole, edge exclusions, dicing losses, contacts, power switches, routing and redundancy. **Even the 8B case exceeds a 50% silicon allocation. The 14B case exceeds the entire disc.** This particular small 55 nm reference cannot establish density at other nodes.

| Model / groups | Stored GB | Macros | Area mm² | Active banks | Average read GB/s | ROM rail mW | Rail mJ/token | Conditional input W |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B / 48 | 4.306 | 262,944 | 6,453 | 288 | 225.84 | 268.38 | 1.995 | 1.405 |
| 8B / 56 | 4.308 | 263,088 | 6,457 | 336 | 256.85 | 301.26 | 1.970 | 1.582 |
| 8B / 64 | 4.306 | 263,040 | 6,455 | 384 | 286.26 | 332.45 | 1.949 | 1.760 |
| 8B / 72 | 4.306 | 263,088 | 6,457 | 432 | 314.19 | 362.12 | 1.935 | 1.934 |
| 8B / 84 | 4.313 | 263,592 | 6,469 | 504 | 354.20 | 404.74 | 1.922 | 2.175 |
| 14B / 96 | 7.577 | 462,528 | 11,351 | 576 | 415.08 | 491.67 | 3.499 | 2.514 |

[The accounting](service.py) uses the [cadence cost rows](../cadence/cost.csv) with predictive logic, random traffic, local controller, continuous clocks and 2.565 accepted tokens per pass. It performs one full target read and one wake per installed bank per pass. It charges no extra read per verified position. It removes the previous ROM event charge **and** the capacity retention term embedded in common power, then adds this subtotal at 90% conversion efficiency. The existing link and controller charges stay in place. At 56 groups, P=163 and P=196 yield 138.61 and 123.35 tokens/s, 276.32 and 249.78 mW ROM rail, and 1.485 and 1.383 W input respectively.

- At 56 groups, P=138, the 1.2 V, 85 °C subtotal includes 265.38 mW in internal ROM reads, 0.30 mW clock-pin charging, 5.20 mW enabled leakage, 0.05 mW prewarm standby, 30.05 mW sleep and 0.27 mW for wake events. Clock charging uses one C × V² per 64-bit read at the library clock pin. No repeated deselected edges are charged. Q launch, active address and clock distribution, data staging, level conversion, thermal constraints, alignment and supply losses beyond the existing allowances need separate work.
- The accounting conservatively reserves six enabled islands per group continuously, plus standby for the replacements over each serial wake interval with handoff reserve. Other banks use the [isolated sleep estimate](../overlap/width.csv) for two stacked 896-device headers. Replacing power gating with simple deselection makes enabled plus standby leakage alone 2.374 W and takes player input to about 4.180 W. The slow/hot column is internal read energy only. Its voltage has no corresponding header calibration here.

## Wake and current risk

[Six-bank rail simulation](rail/README.md) · [Collection wiring](../distribution/README.md)

For 56 groups the lowest-concurrency calendar starts waking all 336 replacements one at a time, 1 ns apart, **354 ns before TX**. The last begins 9 ns before its first possible read. Retire the old set only after the last result reaches the stage register. Full sets turn over no faster than every 12,370 ns with dense packing. The shortest 8B projection fill allows 4,608 ns. Known weights permit this prefetch during fill without predicting whether a subsequent speculative pass will be accepted. The [startup sensitivity](startup.csv) also charges another full lead once per pass or at every set, holding the rest of cadence time fixed. A controller that power-cycles at every projection or aborts prewarmed passes would incur extra wakes.

The 896-device isolated peak is 87.76 mA. Simultaneous starts across 56 groups sum to 29.49 A if independent peaks coincide. A four-group pattern staggering one switch per group every 4 ns, phase-shifted by 1 ns, leaves 14 coincident starts across 14 regions, about 1.23 A. Serial starts limit the count to one per ns. These sums describe concurrency hazards, **not a bound on actual rail current**. They exclude overlapping tails, shared impedance and concurrent reads. Two nominal 6.888 mA read pulses per group alone sum to 0.77 A if aligned. The [previous four-group supply simulation](../overlap/README.md) found +5.32 mV margin at a 1 ns stress pulse and −7.92 mV at 0.75 ns even with low impedance. It used four enabled and four replacement banks per group. The new six-bank transient test confirms the sensitivity to pulse shape. Physical wake characterization is still needed.

## Reproduce

From this folder run `python3 -B schedule.py`, `python3 -B service.py` and `python3 -B test_service.py`. These run offline using the saved numeric inputs. To refresh the additional pin and timing maxima, `python3 -B view.py` downloads the [pinned public release](../../reader-prototype/rom/README.md), checks its SHA-256 and processes the library in memory. No vendor files are stored here. The public release describes an all-zero image. A real model requires programmed masks, test coverage and applicable fabrication rights.
