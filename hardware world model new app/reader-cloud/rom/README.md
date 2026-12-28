# Can most of the model storage stay asleep?

[System study](../README.md) · [Header sweep](headers.csv) · [Shared supply](power_delivery.csv) · [Capacity projections](capacity.csv)

**A 4.25 GB model would leak 4.015 W if every 16 KiB island behaved like the enabled 55 nm reference at 85 °C.** Deselecting every island still gives 2.339 W. With 64 enabled, 64 prewarmed and the rest disconnected, the illustrative leakage and wake-up projection at 10 tokens/s falls to 18.59 mW with 512 parallel devices in each of two series headers. That size **misses the default concurrent-read voltage screen**. Widening each header to 640 devices passes that particular screen and raises the projection to 22.82 mW. Internal reads add 43.91 mW under the same small-macro assumptions.

The large reduction depends on off-state current that has **never been calibrated against a power-gated ROM**. The data here support a switch-sizing and supply-risk study. A real 28 nm or 7 nm mask ROM could differ in leakage, active energy, geometry, address distribution and recovery time.

## Separate enabled and standby leakage

The [earlier library analysis](../../reader-prototype/rom/README.md) uses a [pinned 2,048 × 64 via ROM release](https://github.com/openecos-projects/ics55_ecos_rom/releases/tag/rom-v1-55ddd6056b60518fb0f32e653f256c60e1a10360cf74d2801c1e50217a20ccb5). Its [corner table](../../reader-prototype/rom/corners.csv) contains the following typical-process values at 1.2 V. Deselecting the macro leaves it connected to the supply.

| Temperature | Enabled leakage | Standby leakage | Internal read | Minimum period |
|---|---:|---:|---:|---:|
| 25 °C | 1.418 µW | 0.968 µW | 8.179 pJ / 64 bits | 2.191 ns |
| 85 °C | 15.476 µW | 9.016 µW | 8.266 pJ / 64 bits | 2.325 ns |

Each parameter occupies 4 bits plus 0.25 bit for the scale, from one 16-bit scale per 64 weights. Capacity here uses **decimal GB** and binary 16 KiB islands. For 8 billion parameters, 4,250,000,000 bytes divided by 16,384 and rounded up gives 259,400 islands. For 14 billion, 7,437,500,000 bytes give 453,949 islands. At the reference LEF footprint these hypothetical arrays alone span about 6,366 and 11,141 mm², before switches, routing, repair rows and interfaces. The projections do not establish physical fit.

## One isolated supply island

[header.py](header.py) sweeps 60 ngspice decks. Each connects a 1.2 V supply through one or two series PMOS headers. Each stage has 16, 64, 256, 512 or 640 parallel 0.72 µm-wide, 60 nm-long devices. Virtual-rail capacitance is 2, 10 or 40 pF. Temperature is 25 or 85 °C. The models come from the [pinned ICsprout55 community conversion](../../reader-prototype/analog/analog.py). The negative Dvt0 warning is retained in the results.

The memory itself is a resistor chosen to draw the library standby power at 1.2 V, plus a synthetic current pulse carrying the charge of one 64-bit read. It tapers below 0.6 V. Its 1 ns effective width is an assumed current shape. The header circuit contains no decoded array, bit lines or sense amplifiers. The test begins at a settled off-state operating point. It turns on at 2 ns, reads at 32 ns and turns off at 42 ns. Leakage during the actual discharge, isolation cells and sequencer losses remain uncertain.

The screen requires an initial virtual rail below 0.6 V, first crossing of 1.14 V within 8 ns and at least 1.14 V during the read window. Thirty cases pass. At 85 °C and 10 pF, examples from the sweep are as follows.

| Parallel devices × series stages | Total channel width | Off-state draw | Wake to 95% | Wake energy | Minimum during read |
|---|---:|---:|---:|---:|---:|
| 256 × 1 | 184.32 µm | 452.6 nW | 0.495 ns | 14.14 pJ | 1.1448 V |
| 512 × 2 | 737.28 µm | 65.5 nW | 0.505 ns | 16.01 pJ | 1.1456 V |
| 640 × 2 | 921.60 µm | 81.8 nW | 0.445 ns | 16.41 pJ | 1.1569 V |

The 512 × 2 example draws a 52.77 mA wake peak from an ideal supply. Its 16.01 pJ includes 15.24 pJ of source energy above awake standby and 0.76 pJ for ideal gate recharge. The latter is supply voltage times integrated gate charge. At 2 and 40 pF, total wake cost changes to 4.57 and 58.89 pJ. The read-current integral is a consistency check against the injected library event. Adding it again to the library read energy would double count.

## Sixteen islands sharing a supply

[pdn.py](pdn.py) explicitly switches sixteen 512 × 2 islands at 85 °C. A 50 mΩ supply loop has 0.15 or 0.65 nH inductance. Bulk decoupling of 2 or 10 nF has 15 mΩ series resistance and 20 pH series inductance. There is another 20 pF on the common rail. Island capacitance is 10 or 40 pF. The two leakage laws are a resistor and an exponential current source with a 2 V⁻¹ slope. Both reproduce the same 1.2 V standby point. They give nearly the same supply draw in sleep, 65.51 and 65.64 nW per island, even though their virtual off voltages differ, 8.74 and 2.58 mV. Neither law is fitted to measured low-voltage memory behavior.

A pass requires the shared rail to stay within 1.14–1.26 V and each virtual supply to reach and remain above 1.14 V from 4 ns after its own turn-on through the end of the transient. Every cell below summarizes eight combinations of loop inductance, decoupling and leakage law.

| Start spacing | Passing at 10 pF | Worst droop | Passing at 40 pF | Worst droop |
|---|---:|---:|---:|---:|
| Simultaneous | 0/8 | 14.33% | 0/8 | 16.46% |
| 0.25 ns | 8/8 | 3.03% | 6/8 | 8.49% |
| 1 ns | 8/8 | 1.78% | 8/8 | 3.10% |
| 4 ns | 8/8 | 1.45% | 8/8 | 2.02% |

**This supply test covers wake-up only.** At 10 pF the isolated read leaves just 5.6 mV above the selected minimum. Even a 1.45% dip on a 1.2 V source is about 17 mV. The two minima come from different circuits and times. The [separate overlap experiment](../overlap/overlap.py) checks this interaction with eight islands on a synthetic 50 mΩ, 0.65 nH loop and 2 nF decoupling. Four islands alternate reads while four more switch on before handover. Each test includes 40 nominal reads. The [worst rail margins](../overlap/results.csv) include the common rail and the virtual supplies treated as ready.

| Wake schedule at 85 °C, 10 pF | 512 × 2 | 640 × 2 |
|---|---:|---:|
| Reads only | +0.45 mV | +11.65 mV |
| Four wake together | −23.84 mV | −25.97 mV |
| 4 ns spacing, first wake aligned to read | −3.90 mV | +5.32 mV |
| 4 ns spacing, first wake delayed 1 ns | +0.45 mV | +11.65 mV |

Staggering and the offset relative to reads both matter. A wider device improves local read voltage but can worsen common-rail disturbance during simultaneous turn-on. The 640 × 2 case has limited margin even in the passing aligned test. The [16- and 32-island supply tests](../overlap/README.md) show where concurrent groups fail. An extracted supply network and a validated memory load are still needed.

## Capacity, rate and scheduling

[scale.py](scale.py) prices enabled leakage on the serving set, standby leakage on any prewarmed set and the simulated off-state draw on every other island. It assumes one cold start per touched island per token, packed sequential access and no retries. The 2B-active sensitivity keeps the whole 8B or 14B capacity present. Sparse accesses scattered across many islands could require more starts. Wake power equals cold starts per second times wake energy. Internal read power equals delivered body bits per second times the library energy per 64-bit read divided by 64.

At 85 °C with 10 pF per island, one serving and one prewarmed set, the dense cases give these **reference-macro projections**. The last column adds internal reads to the wider 640 × 2 result.

| Model | Tokens/s | 32-lane groups | Asleep | Leakage + wake, 512 × 2 | Leakage + wake, 640 × 2 | Internal reads | ROM subtotal, 640 × 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8B | 10 | 16 | 99.951% | 18.59 mW | 22.82 mW | 43.91 mW | 66.74 mW |
| 8B | 150 | 95 | 99.707% | 26.87 mW | 31.11 mW | 658.67 mW | 689.77 mW |
| 14B | 10 | 16 | 99.972% | 31.37 mW | 38.77 mW | 76.84 mW | 115.62 mW |
| 14B | 150 | 166 | 99.707% | 47.00 mW | 54.41 mW | 1,152.66 mW | 1,207.08 mW |

For the 512 × 2 example with 8B at 10 tokens/s, the hot leakage and wake term comprises 0.990 mW enabled, 0.577 mW prewarmed, 16.984 mW asleep and 0.0415 mW waking. At 25 °C the combined term is 1.16 mW. A system budget using a different per-bit ROM allowance should replace the internal-read column while keeping static and wake costs distinct.

Two 64-bit macros deliver one 128-bit beat. A second pair takes the next beat, giving each macro a 4 ns cycle. That meets the two typical corner periods above. The reference slow 1.08 V, 125 °C period is 5.192 ns, requiring at least three alternating pairs at full rate. A 500 MHz digital timing pass therefore does not certify the memory timing.

Four islands per group drain in 8,192 ns of uninterrupted service. The projection compares that lead time with a 4 ns scheduling slot per wake region. The simultaneous-current column multiplies the single-island peak by the number of concurrent starts. It is an ideal-source stress estimate. The separate sixteen-island and eight-island simulations include shared supply impedance. The capacity table itself does not. The lead and raw-rate flags screen scheduling arithmetic. They omit address latency, channel skew, buffering and extra escapes. At 10 tokens/s the study fixes 16 groups. At the faster rates it sizes groups for 85% utilization after one comma per 136 data beats.

## Matching the full-system budget

The [system calculation](../system.py) uses the wider 896 × 2 header and three pairs of 64-bit banks per set, adds the optional [integrity trailer](../digital/check/README.md) to stored capacity and reads when enabled, and reserves additional time for work outside the link. Its group counts therefore differ from the memory-only table. The extra 128-bit trailer per 136 payload beats increases stored bits by 1/136. Commas and escape markers are generated by TX.

For the [512-wire system](../system.csv) at 8B and 10 tokens/s with the checker enabled, 261,307 islands cost 32.218 mW static plus 0.045 mW of wake-up. At the assumed 0.30 pJ/bit the reads add 102.75 mW, including parity. The cold starts use the simulated header estimate at 85 °C. The 0.30 pJ/bit term is a separate sensitivity assumption. The calculated 55 nm reference event instead gives 8.2656/64 = 0.12915 pJ/bit at this temperature.

## Reproduce

Run from this directory with Python 3, NumPy 2, curl and ngspice 47. The overlap replay also accepts ngspice 42. The simulator scripts verify the external models by SHA-256. The capacity calculation reads the header CSV and can run separately.

```sh
python3 header.py --workers 4
python3 pdn.py --workers 4
python3 scale.py
python3 ../overlap/overlap.py --workers 3
```
