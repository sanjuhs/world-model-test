# Four-phase analog reader with 32 physical data lines

The 32-wire array passed the tested 2 Gb/s timing and voltage checks at **475 ps sampling / 400 ps capture at TT** and **665 ps / 540 ps at the slow, hot corner**. Four bits per lane per 500 MHz digital cycle give 64 Gb/s across the array. The settings are selected for these synthetic traces. Physical phase generation, calibration and tolerance to drift remain open.

| Selected 512-bit replays | Random | Correlated | Minimum signed pad margin |
|---|---:|---:|---:|
| 1.20 V, 27 °C | 96.96 fJ/bit | 80.07 fJ/bit | 70.91 mV |
| 1.08 V, 125 °C | 77.20 fJ/bit | 64.67 fJ/bit | 27.12 mV |
| 1.08 V, 125 °C with offset signs flipped | 77.18 fJ/bit | 64.63 fJ/bit | 28.83 mV |

**Ten picoseconds mattered.** At 675 ps the two longer hot traces still decoded correctly but both fell short of the 25 mV guard. Selecting 665 ps from those waveforms and rerunning both data patterns and both offset assignments passed all 2,048 decisions. The worst case left only 2.12 mV beyond the chosen guard. The [complete local results](handoff.csv) retain the original failures and the four tuned runs.

![Shared reference excursions and typical-corner energy](array.png)

## What each run tests

- [array32.py](array32.py) builds 32 explicit data wires, 31 adjacent coupling capacitors, 32 NMOS push-pull drivers, 128 StrongARM-style clocked PMOS-input comparators, 128 cross-coupled NOR holding latches and 128 output buffers loaded by 10 fF each. All 32 comparators for one phase share an edge. Every comparator shares the same reference. The [transistor definitions](../../reader-recheck/analog/cells.inc) reuse the prior SVT devices.
- Four 500 MHz one-hot pulses select four buffered digital inputs per lane through CMOS transmission gates. Two extra latches per wire capture phases 2 and 3 while phase 0 is active. They preserve those values through the following digital launch. The first select pulse begins 1 ns after the digital launch. The predriver has complementary CMOS stages and separate NMOS pull-up and pull-down gates.
- The transmitter drives 0.30 V through a 12 Ω series resistor, 0.25 Ω line, 0.65 nH and 0.8 pF, plus 0.04 pF to each adjacent wire. The heavier design changes these to 8 Ω, 0.30 Ω, 2 nH, 3.2 pF and 0.18 pF and uses larger drivers. Both include an additional 0.2 pF allowance for ESD load, except where varied. Only capacitance is modeled. No clamp or contact qualification follows from these values.
- Two 100 Ω resistors between 0.30 V and ground produce a 150 mV reference with 50 Ω source impedance. One 10 pF capacitor has 0.1 Ω series resistance. Each comparator sees a signed 25 mV offset via a series voltage source. Charge can flow back through this source to the shared divider. Signs alternate with phase and wire. A separate run reverses the entire assignment. A ±20 ps repeated phase displacement follows the order −, +, +, − on receive strobes. These are deterministic stresses, with no statistical sigma or BER interpretation.
- Each UI is 500 ps. The [original synthetic bytes](../../experiments/data/slice_payloads.csv) are grouped four consecutive eight-lane rows at a time, then serialized LSB first. Each wire carries eight bits per test or sixteen in the longer checks. Eight cyclic warm-up UI precede the integral and look-ahead supports delayed sampling. A 256-bit data window is two complete 128-bit digital words. All bits count as raw data. Framing, gaps and useful throughput belong to the system calculation.

## Hosted sensitivity sweep

The [27 Linux runs](array.csv) use identical netlists to the local generator, verified by SHA-256. Ubuntu used ngspice 42, Python 3.12.3 and NumPy 1.26.4. Of 27 runs, 18 passed the analog guard at the original capture phase. The hot early-sample and heavy-load runs had seven and two wrong decisions respectively. Other failures were caught by voltage or settling checks. The hosted jobs cover analog behavior. The separate local handoff analysis checks the digital timing.

| Random TT at 425 ps sample, 400 ps capture | Minimum pad margin | Reference peak-to-peak | fJ per raw bit |
|---|---:|---:|---:|
| Nominal 50 Ω, 10 pF bypass | 56.96 mV | 0.617 mV | 95.42 |
| 250 Ω, 1 pF bypass | 56.53 mV | 5.122 mV | 89.79 |
| 10 Ω, 40 pF bypass | 57.00 mV | 0.167 mV | 123.54 |
| No additional ESD capacitance | 78.29 mV | 0.633 mV | 91.46 |
| Zero comparator offset | 81.86 mV | 0.616 mV | 95.38 |
| No phase displacement | 62.86 mV | 0.600 mV | 95.43 |
| Heavier route and driver | 35.46 mV | 0.605 mV | 175.37 |

At TT the nominal reference stayed within 0.18 mV of its target at the evaluation edges. The 25 mV imposed comparator offset and the extra shunt load had much larger effects on the worst voltage guard. The divider dissipates continuously, so a lower impedance improves reference stability at a power cost. Halving the maximum solver step from 6 to 3 ps changed the nominal energy by 0.032% and the input margin by 0.30 mV. On the same netlist, the local ngspice 47 result differed from the hosted nominal energy by less than 0.003%.

The alternating aggressor sends opposing neighbors on successive UI. Every phase then sees a constant value from one quartet to the next. Its large timing window therefore describes static outputs. It exercises the wire coupling without checking the delay of output transitions.

## Matching the digital ports

The [port report](../digital/ports.csv) gives the arrival and constraint bounds for each of the four phases. Initial tests use a broad TX delay spread of 257–410 ps at TT and 451–704 ps at SS. The `ports` runs use 300–401 and 528–699 ps respectively, rounding the quarter-rate delays outward. Lane and phase permute the spread. The input pin waveform has a 20 ps full swing transition.

| Initial 256-bit trials | Typical | Slow, hot |
|---|---:|---:|
| Core supply / temperature | 1.20 V / 27 °C | 1.08 V / 125 °C |
| Sampling phase from corresponding TX select | 475 ps | 675 ps |
| Digital capture after phase 3 input strobe | 400 ps | 540 ps |
| Minimum signed pad margin | 75.40 mV | 30.69 mV |
| Shared reference peak-to-peak | 0.660 mV | 0.586 mV |
| Random data energy | 95.39 fJ/bit | 75.95 fJ/bit |
| Correlated data energy | 76.19 fJ/bit | 61.45 fJ/bit |
| Clock-on idle energy | 43.67 fJ/slot | 35.66 fJ/slot |

The clock-on idle rows use these initial settings. Using hot idle power with the 665 ps sample setting assumes the 10 ps shift has negligible effect on idle draw. The receive strobe starts before the final local clock buffers. For the settings above the actual local clock half-rail crossing follows the strobe by about 55 ps at TT or 92 ps at SS. Late evaluation accounts for the delay through the TX, wire and RX buffers. Nominal sampling phases longer than a UI intentionally consume pipeline latency.

**What passes.** At the local falling edge, check the signed difference between each pad and the instantaneous offset reference across ±25 ps in 5 ps steps. Require ≥25 mV throughout. Verify the expected data one UI after comparator trigger and again at the 128-bit capture, requiring ≤25% or ≥75% of the core voltage there. `pass_screen` combines these checks. The reported `setup_ps` and `hold_ps` give the contiguous output-valid window around capture on a 1 ps grid. They are capped at 500 and 1,000 ps and precede any digital requirements.

[handoff.py](handoff.py) also detects actual 50% transitions at the 128 output pins and checks 30–70% slew. Relative to the previous capture, subtract phase index × 500 ps. Intersecting the four normalized port windows yields 160.040–611.450 ps TT and 243.068–443.975 ps SS. `pass_interface` requires the analog checks, no lost or extra transitions, ≤50 ps observed slew and all 50% crossings within that conservative intersection. [Per-phase transitions](byphase.csv) and [digital sensitivity runs](../digital/guard.csv) permit a closer comparison.

Both capture settings are evaluated on the same analog traces. The digital consumer edge is an analysis point, with the electrical load of the next stage represented by the 10 fF output capacitor. The original 575 ps hot sampling point gives just 6.78 mV of pad margin. Capturing 400 ps after phase 3 also misses the common setup bound by 77.2 ps. Choosing 675 ps sampling and 540 ps capture recovers the observed random and correlated data. Reversing the signed offsets leaves only 27.0 mV minimum input margin. Across all phases the stricter 25–75% logic-level comparison then leaves just 0.34 ps against the common setup deadline. This additional comparison asks more than the digital 50% timing specification. A bench design still needs a phase calibration method and margin for drift.

The common bound deliberately applies phase 0’s hot setup deadline to the later phases too. Against the individual phase limits in [the port report](../digital/ports.csv), the reversed-offset case has 9.50 ps of hold and 66.57 ps of setup reserve even at the stricter logic thresholds.

**Longer traces change the conclusion.** On the 512-bit repeats at 675 ps, every hot-corner bit matches, but the minimum pad margins fall to 24.23 mV random and 23.74 mV correlated. Both miss the predefined guard. The 625 ps short check gives 21.37 mV. These failures are retained in the data. The longer TT runs still pass, consuming 96.96 and 80.07 fJ/bit respectively.

In the four tuned hot runs, normalized 50% crossings spanned 272.32–413.13 ps. The longest 30–70% slew was 33.86 ps. Against the common port envelope, the 50% check leaves at least 30.85 ps of setup and 29.25 ps of hold, while the 25–75% comparison leaves at least 8.29 and 8.91 ps. The dedicated digital sensitivity report uses a wider range and adjusts for slew. These short, repeated patterns cannot establish an error rate.

## Energy accounting

[Active results](handoff.csv), [clock-on idle](idle.csv) and [native waveform samples](sample.csv) use signed supply currents. Integrate −V × I over the same data window for all seven rails and divide by wire count × UI count. W × ps gives pJ. The per-rail totals cover the following circuits.

- TX 4-to-1 serializer, its input buffers and latches, predrivers and low-swing output rail.
- Both ends’ physical local clock trees. Each TX phase uses three inverters sized 4×, 20× and 24× plus 25 fF on each final polarity. Each RX phase uses 6× and 32× inverters plus 45 fF. All clocked gate loads are explicit. The two local trees consume 8.49 and 11.53 fJ/bit in the typical random run.
- RX comparators, latches, loaded output inverters, and reference divider draw. The nominal divider alone needs 0.30² / 200 = 0.45 mW, or 7.031 fJ per raw slot at 64 Gb/s. Its bias current continues through idle.

Idle drives digital inputs low while all clocks continue. `total_fJ` in that file is energy per empty slot and payload is zero. External digital launch power, forwarding and recovering the source clock, generating and tuning four phases, supply conversion, pad protection leakage and board-level return paths remain separate. The input sources drive first-stage gates from ideal waveforms. The offset sources represent device error. They are not implemented reference rails.

## Reproduce

Use Python 3.10 or newer with NumPy and [ngspice](https://ngspice.sourceforge.io/docs.html) on the executable path. Plotting also needs Matplotlib. Local replay used Python 3.12, NumPy 2.2.6 and ngspice 47. The [same pinned loader](../../reader-prototype/analog/analog.py) fetches four model files from the [public ICsprout55 community adaptation](https://github.com/openecos-projects/icsprout55-pdk/tree/c8af27462417697b366abfd0d438295e0a8517e6/community/pr-58/model/ngspice) using curl, checks SHA-256 and prepares private temporary copies for each process. The SVT model's negative Dvt0 warning is retained. These preview models have no demonstrated calibration for this interface.

Run in this directory. The smoke case has two wires for fast setup validation. Each full-width job simulates 32 wires together. The cloud workflow uses disjoint shards, indexed from zero, and retains each result as soon as it completes. [collect.py](collect.py) checks each deck hash against a fresh netlist. [handoff.py](handoff.py) reruns the two reference decks and adds timing checks, longer patterns and clock-on idle. Allow several minutes per job. Jobs can run concurrently.

```sh
python array32.py --case smoke --out runs
python array32.py --list
python array32.py --workers 5 --out runs
python collect.py runs
python handoff.py --workers 5 --out .
python plot.py
python -m unittest -v test_array32
```

For parallel execution on multiple hosts, replace the full array command with `python array32.py --shard 0/14 --workers 2 --out runs` and repeat with shard indices 1 through 13. Collect the files under one parent directory. The [Linux job configuration](../cloud/array.yml) records the environment and scheduling. All output files contain simulation results only.
