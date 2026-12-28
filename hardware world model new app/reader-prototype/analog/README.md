[Reader prototype](../README.md) · [Digital protocol](../digital/README_rtl.md) · [Bench plan](../bench.md) · [Earlier linear model](../../experiments/slice.md)

# Eight data wires and one forwarded clock in ngspice

The simulated removable path consumed **15.57 mW on random bytes and 13.23 mW on correlated four-bit data** at 5.3125 Gb/s useful. The fixed path already consumed 10.86 and 9.20 mW respectively. In this circuit the forwarded clock alone costs about 5.64 mW on the removable path. Testing a lower-capacitance route and sharing one clock across more lanes could therefore save more than changing the contacts alone. A wider clock fanout will also change tree power and skew.

![Simulated power for fixed and removable paths, with one data and clock waveform](analog.png)

## Matched target replay

The [testbench stimulus](../digital/tb.sv) accumulates 425 credits each ten-cycle slot and spends 512 per active slot. We reproduced one period of this schedule using the [archived bytes](../../experiments/data/slice_payloads.csv). An active slot carries 0 then 1 on each wire, then eight bits per wire, least significant first. An idle slot drives ten zeros. The inverted 1 GHz source clock continues through idle slots. The reader samples on the rising edge after receiver buffering. Each path delivered 425 × 64 = **27,200 verified payload bits in 5.12 µs** for each trace. This includes the target's 6.25% allowance for model metadata, represented as payload. The 20% framing cost is separate.

| Traffic | Fixed B | Removable C | C − B | C total pJ/bit | C − B pJ/bit |
|---|---:|---:|---:|---:|---:|
| Random | 10.865 mW | 15.570 mW | 4.705 mW | 2.931 | 0.886 |
| Correlated four-bit | 9.200 mW | 13.227 mW | 4.028 mW | 2.490 | 0.758 |

Read the [target and continuous results](schedule.csv) and [per-chunk integrals](chunks.csv). Continuous replay sends the same 425 words in 4.25 µs, or 6.4 Gb/s. The corresponding clock-on estimate combines full activity and an [idle data replay](parked.csv) in a 425:87 ratio. The direct results differed by less than 0.00058 mW from this estimate on the matched traces. Short traces can mislead. For example, extrapolating from only the first eight random words gives 16.135 mW on C.

**Boundary for system accounting.** These are gross analog rail costs. B and C include one data driver and receiver per wire, clock driver and receiver, and charging the external load. The paired difference includes the joint's effect on these devices. Neither path subtracts an integrated local wire. When combining with digital power, add the corresponding analog total once and exclude the external load from digital. The ideal sources driving first-stage TX gates are outside the four supply integrals. Digital launch loading covers that boundary by approximation. The RX outputs have 5 fF local proxy loads including the forwarded clock. Actual pin and routing capacitance must replace these at integration. Keep clock-tree, input-load and pad accounting distinct. ROM reads, inference, voltage conversion and upstream digital clocks are outside this study.

For scale, 64 identical C slices and clocks at target would consume about 0.996 W random or 0.847 W correlated before the rest of the system. Multiplying by 64 assumes independent slices, no shared clocks and unchanged loading. A verdict on net transfer cost also requires the displaced local path. This design gives little room under a 1 W system target.

## Circuit and assumptions

[The generated deck](example.cir) models nine parallel single-ended wires. Every line has four TX inverters with multiplicities 1, 5, 25 and 125, then a 12 Ω series resistor, lumped series R and L, a shunt C, a high-impedance receiver with two inverters of multiplicities 1 and 4, and a local output capacitor. Each adjacent pair including lane 7 and clock has a coupling capacitor. The CMOS unit uses drawn 360 nm NMOS and 720 nm PMOS widths, 60 nm lengths and the PDK's 0.9 geometry scale. The control sources have 20 ps ramps. There is no parallel termination. A 1.2 V core driver is a proxy for an interface, with no actual ESD clamps, pad cell, package model or extracted layout.

| Line component | Series R | L | C to ideal return | C per adjacent pair |
|---|---:|---:|---:|---:|
| B, fixed path | 0.20 Ω | 0.90 nH | 2.20 pF | 0.12 pF |
| Low joint addition | 0.03 Ω | 0.40 nH | 0.35 pF | 0.02 pF |
| Typical joint addition | 0.10 Ω | 1.10 nH | 1.00 pF | 0.06 pF |
| High joint addition | 1.00 Ω | 2.80 nH | 3.50 pF | 0.35 pF |

C adds the selected joint to B. Values are assumed sensitivity points. PDK corners change the transistors separately. The [80 busy sweeps](results.csv) use eight words per wire except for the 32-word length check. These cover 0.8–2 Gb/s per lane, 1.08–1.32 V, light and heavy board loads, TT at 27 °C, SS at 85 °C and FF at 0 °C. At 0.8 Gb/s raw, the 5.12 Gb/s payload ceiling misses the requested throughput. Blank target entries indicate insufficient capacity or an invalid capture. The gated estimate assumes ideal shutdown to static current between bursts. Only the clock-on case matches the digital protocol.

| Selected random C case | Active power | Data pad guard | Minimum RX data lead |
|---|---:|---:|---:|
| Typical | 18.28 mW | +314 mV | 481 ps |
| Low joint | 14.58 mW | +331 mV | 481 ps |
| High joint | 31.54 mW | +301 mV | 441 ps |
| Data launched 150 ps late, all RX loads 15 fF | 18.33 mW | +321 mV | 329 ps |
| Data launched 165 ps late, all RX loads 25 fF | 18.37 mW | +321 mV | 314 ps |
| Data launched 350 ps late, all RX loads 15 fF | 18.33 mW | −98 mV | 123 ps |
| SS, 1.08 V, 85 °C, 4.5 pF board plus high joint | 26.97 mW | −125 mV | Clock failed |

Six busy sweeps failed the guard. Both paths on both traces failed the pad screen at 350 ps skew even though receiver centers decoded. Both hot, heavily loaded C traces lacked a valid recovered clock sequence, so their power is for attempted transfer only. The 150 ps skew sensitivity passes both traces. The `estimated_wiring` point approximates a higher post-routing load by using 25 fF on every receiver output and 165 ps late launch. It also passes both busy traces on both paths, with as little as 313.44 ps between a data crossing and capture on C. This eight-word sensitivity check cannot establish timing closure. Data lead and hold are distances to the nearest data threshold crossings before and after an actual received rising edge, **before** any setup or hold requirement. No receiver flip-flop is modeled.

## Measurement and limits

- Integrate −V × I on each of four independent TX/RX data and clock supplies at the simulator's time points. Clip precisely to launch-window boundaries by interpolation. Watts times ps gives pJ. Divide total energy by payload bits only after matching all symbols, headers and idle slots. Dynamic energy subtracts the all-low, clock-off operating power measured from 0.5 to 1.5 ns. This static reference is about 0.265 µW for the nominal slice. The running-clock idle is a separate simulation.
- Split long traces into up to 32 slots per deck. Replay the actual preceding slot for settling, wrap at the period boundary, then include lookahead for delayed sampling. Integrate only the contiguous requested windows. This captures cross-boundary transitions while excluding startup. Chunks approximate a continuous steady-state simulation. The maximum step is 8 ps. Halving it changed eight-word nominal power by less than 0.04% across B/C and both traces.
- Compare data with a 50% threshold at the corresponding recovered clock edge, both at the pads and after the receiver. Check one rising edge per UI with ordered delay and reject slips over 0.45 UI. Guard checks require 30%/70% logic levels over ±0.10 UI in 0.01 UI steps. Check clock high and low a quarter and three-quarters of a UI after each rising edge. These tests cover the replayed patterns only.
- The assumed ideal return and lumped network omit mutual inductance, reflections, supply noise, contact intermittency, layout mismatch and clock jitter. In the random target run the C pads span about −0.098 to 1.280 V. Without real clamps these excursions can change receiver currents and reliability. A positive guard says nothing about safe clamp current, wear, BER or full-array simultaneous switching. See the [physical checks](../bench.md).

## Reproduce

Use Python 3.12, NumPy and Matplotlib from the [pinned experiment requirements](../../experiments/requirements.txt), curl and [ngspice 47](https://ngspice.sourceforge.io/docs.html). The original run used a multicore laptop with up to ten parallel simulator workers for the long traces. Allow roughly 10–20 minutes for a complete replay depending on CPU load and worker count. A quick check runs six nominal decks.

```sh
python analog.py --quick --workers 3
python analog.py --workers 8
python plot.py
python -m unittest -v test_analog
```

[analog.py](analog.py) downloads four checksum-pinned files from the [public ICsprout55 community ngspice adaptation](https://github.com/openecos-projects/icsprout55-pdk/tree/c8af27462417697b366abfd0d438295e0a8517e6/community/pr-58/model/ngspice) into temporary storage. Use `--models` with an external directory to cache them. The temporary wrapper omits unused non-SVT includes. The 1.2 V SVT BSIM4 cards are unchanged. Runs select the pre-layout sections with HSPICE compatibility. This [preview PDK](https://github.com/openecos-projects/icsprout55-pdk) and the community translation have no demonstrated calibration to this interface. The simulator warns about a negative PMOS Dvt0. The original value was retained. No model files are redistributed.

[Run index](runs.csv) records the generated deck hashes, solver, sample counts and warnings. There are 232 unique runs. Identical decks are simulated once. [Representative solver log](example.log) omits progress chatter. [First random frame](frame.csv) contains native solver samples, source currents in A, voltages in V and time in ps relative to the frame. Index 8 is the clock. [Plot script](plot.py) and [automated checks](test_analog.py) use these artifacts.
