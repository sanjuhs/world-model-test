[Optimization study](../README.md) · [Original circuit and model provenance](../../reader-prototype/analog/README.md)

# How many wires should share one clock?

**Changing the load saved more energy than sharing the clock alone.** On the short random-byte replay at 1.2 V, increasing from 8 to 64 wires per forwarded clock reduced modeled analog power from 16.13 to 11.24 mW per eight data wires. A lighter route, lighter joint and smaller transmitter reduced that to 4.92 mW. The separate 40-word replay gave 4.82 mW. These are gross analog rail costs. Digital logic, level conversion, power conversion, ROM and inference are outside the circuit.

![Power and clock guard from the short random-byte sweeps](sharing.png)

## One physical simulation per width

[The generator](sweep.py) instantiates 8, 16, 32 or 64 separate data paths and **one** clock path in ngspice 47. It drives every data line, models each adjacent-pair capacitance including the final data-to-clock pair, then samples every receiver on the same recovered rising edge. No post-processing divides an eight-lane clock's energy to estimate its new loading. The last clock inverter sees 25 fF per group of eight, or 25 to 200 fF total. Each data output sees 25 fF. The clock runs at 1 GHz through empty slots. In the main sweep data launches 165 ps later than the start of each unit interval.

The design uses the [pinned ICsprout55 SVT models and earlier solver](../../reader-prototype/analog/analog.py) at typical process and 27 °C. All four rails swing rail-to-rail at the selected voltage. The 1.2 V core devices are a proxy. **The 1.00, 0.90 and 0.80 V results extrapolate beyond the project's 1.08–1.32 V library range.** Even the 1.08 V TT result is a sensitivity point. The [digital views](../../reader-prototype/digital/fetch_pdk.py) pair 1.08 V with a slow, hot corner. Only 1.20 V matches the nominal TT voltage. Separate I/O rails would need actual level shifters.

| Assumed load | Fixed B shunt | C joint addition | C total | Adjacent C path | TX inverter multiplicities |
|---|---:|---:|---:|---:|---|
| nominal | 2.20 pF | 1.00 pF | 3.20 pF | 0.18 pF | 1, 5, 25, 125 |
| light | 1.00 pF | 0.35 pF | 1.35 pF | 0.08 pF | 1, 5, 25, 125 |
| light_reduced | 1.00 pF | 0.35 pF | 1.35 pF | 0.08 pF | 1, 4, 16, 64 |

The fixed path has 0.20 Ω and 0.90 nH beyond a 12 Ω series resistor. Nominal C adds 0.10 Ω, 1.1 nH and 0.06 pF of neighbor coupling. The light joint adds 0.03 Ω, 0.4 nH and 0.02 pF. The light board halves its original 0.12 pF neighbor coupling. These are design targets. A real layout, driver and fixture must validate them.

## Direct replay and the effect of traffic

[Main runs](results.csv) use the same five occupied words and one idle slot on every eight-wire group to control activity. Headers are 0 then 1. Each byte is serialized least significant bit first. All ten bits are low on idle slots. The base streams come from the [fixed random and correlated inputs](../../experiments/data/slice_payloads.csv). Identical groups can hide some coupling patterns.

[Disjoint checks](confirmation.csv) use different archived words in each group, covering 40 words or 2,560 unique payload bits per case. For 32 lanes, each group sends ten words in 13 slots following the rotated credit schedule. For 64 lanes, each sends five in six. The following table gives projected power in mW **per eight lanes** using these controls with the light, reduced-drive removable path.

| VDD | Lanes per clock | Random | Correlated | Minimum RX data lead | Minimum RX clock guard |
|---:|---:|---:|---:|---:|---:|
| 1.20 V | 32 | 5.104 | 3.917 | 369 ps | 354 mV |
| 1.20 V | 64 | 4.822 | 3.630 | 438 ps | 281 mV |
| 1.08 V | 32 | 4.127 | 3.167 | 374 ps | 312 mV |
| 1.08 V | 64 | 3.897 | 2.933 | 443 ps | 222 mV |

All eight disjoint cases passed. Repeating the same five words in every group gave 1.98–2.54% higher power than using 40 distinct input words. This comparison changes both the data selection and the cross-group correlations. Halving the integration step in the eight-wire check changed power by less than 0.03%.

On the 32-wire, 1.08 V short replay, the lighter joint added 0.952 mW per eight for random data and 0.732 mW for correlated data versus the same fixed route and drive. This increment is already included in the C totals.

At 1.08 V the 64-lane clock saves roughly 0.23 mW per eight versus 32 lanes, while losing 90 mV of modeled clock guard. The heavier load delays the clock, which can increase lead time while decreasing hold time. This trade needs a real clock tree. A lumped fanout capacitor omits branch skew, buffering, long-wire resistance and jitter.

## What happens if data launches later?

[Six late-launch runs](late.csv) shift **all data wires** together relative to the source clock at 1.08 V and 1.20 V, using the short random replay and the light, reduced-drive removable path. At 32 lanes, changing 165 ps to 200 ps reduced minimum RX lead to 338 and 335 ps respectively. At 64 lanes, 250 ps gave 357 and 353 ps. A 300 ps launch delay left just 305 and 301 ps of RX lead and reduced the pad guard to +97 and +165 mV. All six cases passed the analog guard. A simultaneous delay approximates late launch across a bus but cannot reproduce a distribution of lane-specific skew.

The [separate digital checks](../digital/results.csv) show negative 64-lane setup slack at TT. Treat 64 lanes as a possible redesign. An analog decision at the pad or receiver cannot clear a timing violation inside the digital logic.

## Reading the numbers

- Integrate −VI separately on the four data and clock TX/RX supplies in each ten-cycle slot. Work is in pJ. A 10 ns slot with 10 pJ consumes 1 mW on average. After the previous slot warms the circuit, integrate exactly the captured slots with interpolated boundaries. Include the actual transitions into and out of idle slots. Off-clock static power uses the prior all-low reference. Idle-slot power includes the running clock.
- The replay's actual rate is `simulated_Gbps`. To project 5.3125 Gb/s per eight, mix mean occupied and idle-slot power at 425/512 duty. This assumes the short replay represents longer activity. `target_mW` includes all wires and their one clock. `target_mW_per8` divides by the number of eight-wire groups. `target_pJ_bit` divides total mW by verified projected Gb/s. [Matched comparisons](pairs.csv) subtract B from C with equal width, drive, rate and workload.
- Use the [same timing screen](../../reader-prototype/analog/README.md) as before. A 50% threshold decodes all symbols on actual received clock edges. The guard requires 30%/70% logic levels around those edges at ±100 ps and clock-level checks at quarter periods, at the pads and RX outputs. Data lead and hold exclude flip-flop requirements. `guard_pass` reports the timing screen. `qualified` additionally excludes extrapolated supplies and has no production qualification meaning.
- **The nominal 0.8 V cases with 32 and 64 wires failed clock recovery** on both traces. Their power is attempted work. No verified energy per bit is credited. Even narrower nominal groups at this voltage can have almost zero pad margin. Clock and pad excursions, the retained negative PMOS Dvt0 model warning, missing ESD clamps and an ideal return limit confidence. No BER was measured.

## Reproduce

Use the [original environment and pinned model downloader](../../reader-prototype/analog/README.md). Model files stay in temporary storage or an existing external cache specified with `--models`. The quick mode prints two checks without changing results. Allow several minutes for all 104 ngspice transients.

```sh
python sweep.py --quick
python sweep.py --workers 6
python plot.py
python -m unittest -v test_sweep
```

[Tests](test_sweep.py) reconstruct input deck hashes, verify unique payloads, recompute power from supply integrals, check B/C differences and exercise failed captures. In the confirmation table, `disjoint=0` denotes the 4 ps time-step check against the ordinary 8 ps maximum step.
