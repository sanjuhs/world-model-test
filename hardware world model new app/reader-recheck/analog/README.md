# Split-rail DDR on two adjacent wires

At 2 Gb/s per wire, 0.30 V output swing and 0.8 pF shunt load, the **simulated data path including the TX multiplexer** drew **95.90 fJ/bit on random data and 80.40 fJ/bit on correlated data**. This corresponds to 0.192 and 0.161 mW per continuously active wire. All 128 decisions per pattern passed the timing and voltage checks when the TX select was advanced 100 ps and the input pair arrived 50 ps after select. Moving select 150 ps later caused three random and one correlated decision errors. The phase setting matters as much as the swing.

These results include local clock buffers on both ends. Add the [forwarded clock](../clock/forward.py), digital logic, phase generation and reference circuitry separately. The [combined simulation](../clock/join.py) already includes the data path. The [earlier single-rail study](../../reader-prototype/analog/README.md) used a different framing and clock design.

![Energy by rail and pad timing margins on two channels](comparison.png)

## Measurements from simulated transients

The initial [rate and skew sweep](results.csv) starts with serialized data to isolate the data line. Each entry shows random / correlated energy per transmitted bit at 0.30 V. The voltage margin column gives the lower result across both traffic patterns.

| Raw Gb/s per wire | Load | fJ/bit without TX mux | Minimum pad margin | Decision errors out of 128 per pattern |
|---:|---:|---:|---:|---:|
| 1 | 0.8 pF | 74.03 / 60.76 | 139.8 mV | 0 / 0 |
| 1 | 3.2 pF | 154.93 / 113.47 | 130.3 mV | 0 / 0 |
| 2 | 0.8 pF | 73.60 / 60.47 | 80.4 mV | 0 / 0 |
| 2 | 3.2 pF | 152.82 / 112.26 | 32.5 mV | 0 / 0 |
| 3 | 0.8 pF | 72.50 / 59.85 | 26.2 mV | 0 / 0 |
| 3 | 3.2 pF | 145.54 / 107.81 | −34.1 mV | 1 / 2 |

At 2 Gb/s, moving serialized data 50 ps later leaves 47.2 mV on the light channel but −9.7 mV on the heavy one. The latter still recovered every bit. Moving 150 ps later corrupts five and 68 bits respectively. At 3 Gb/s the light channel and 0.40 V recovered every bit but had only 18.9 mV minimum margin. The NMOS pull-up loses gate overdrive near the higher rail.

The [serializer, ref offset, timestep and additional payload runs](variants.csv) use the same analog line. At 2 Gb/s, 0.30 V and 0.8 pF, adding the serializer costs 22.31 / 19.93 fJ per bit in the example above. Its own rail accounts for 14.29 / 11.93 fJ. The remaining change includes added predriver switching, so adding only the mux rail to the no-mux result undercounts. The first random and correlated traces have 68 and 44 cyclic transitions per 128 bits. Three further lane pairs on disjoint bytes draw 70.72–72.72 and 56.73–62.08 fJ/bit without the mux. Halving the maximum timestep from 4 to 2 ps changes the two random no-mux energies by under 0.03%.

## Handoff and timing tests

- Read [two lane columns of the original synthetic bytes](../../experiments/data/slice_payloads.csv) LSB first. Each deck checks eight bytes × two lanes = 128 bits, 64 UI, 32 DDR cycles. There is no framing or idle gap. Simulate 12 preceding UI from the cyclic trace and extra trailing UI for capture. With the mux, both parallel bits update together `cq_ps` after the rising select. A transmission-gate latch holds the odd bit during the falling half cycle. The even path is direct through buffers and a transmission gate.
- The ideal 1.2 V DDR input clock rises at 0.5 UI and falls at 1.5 UI, repeating every two UI. TX timing `skew_ps` shifts data or select, positive for late. Input edges take 20 ps. Each active-low evaluation phase is detected at its actual local half-rail crossing. On the 2 Gb/s light baseline these occur 34–52 ps after the clock input.
- Check each output against its source bit one UI after evaluation. The engineering guard requires low ≤0.30 V or high ≥0.90 V on the held output from 0.75 to 1.75 UI after evaluation and ≥25 mV signed pad margin to Vref within ±0.05 UI of evaluation, in 0.01 UI steps. `valid_ps` gives the first grid time after which all outputs stay in range through 1.75 UI. Failed runs retain rail energy per offered bit. `verified_bits` counts only entire error-free replays. `pass_screen` also requires both guards.
- The [paired handoff check](capture.csv) compares all four buffered outputs with the original pair at the next full-rail input clock rising edge. It finds the contiguous 0.30/0.90 V valid interval around that edge on a 1 ps grid, capped at one UI on either side. The [serializer timing sweep](launch.csv) includes paired checks. With 150 ps parallel arrival and 200 ps select advance at 2 Gb/s on the light path, the random pair is stable 325 ps before and 151 ps after capture. Increasing load from 10 to 25 fF changes that to 286 / 164 ps. These are analog intervals before digital setup, hold, skew or jitter.

The [TT timing check](retime.csv) uses the [32-lane gated interface](../digital/interfaces.csv) parallel arrival bounds rounded outward to 257 and 410 ps. Shifting select 207 ps later leaves 50 and 203 ps relative to select. A negative skew of 250 or 300 ps advances select relative to the nominal sampling phase. With an ideal local clock the delayed select passed both timing bounds at both phases. At 250 ps advance the early / late bounds consumed 95.84 / 100.23 fJ per bit. The paired outputs held through 150 / 152 ps after capture, leaving only 14 / 16 ps over the 135.824 ps typical digital hold requirement. Direct 410 ps launch corrupted 32 / 128 bits at 250 ps advance and 22 / 128 at 300 ps. These are two independent relative phase controls. A circuit to produce and maintain them would add power and jitter.

## Electrical and energy boundaries

The [netlist generator](link.py) instantiates [CMOS cells](cells.inc) using 60 nm channel lengths in the public ICsprout55 SVT models. Two inverter chains per wire drive separate upper and lower NMOS gates from 1.2 V. Their output stack charges the line from a separate 0.30 or 0.40 V rail. Both potentials stay inside the nominal core supply. Device body effect, overlap current, loading, and the two-wire coupling are included in the transient. The low-swing interface itself has no demonstrated process calibration.

| Assumed path | Series R / L | Shunt C | Coupling to one neighbor | Source R | Upper / lower NMOS multiples of 360 nm |
|---|---|---:|---:|---:|---:|
| Short vertical | 0.25 Ω / 0.65 nH | 0.8 pF | 0.04 pF | 12 Ω | 18 / 12 |
| Heavier removable | 0.30 Ω / 2 nH | 3.2 pF | 0.18 pF | 8 Ω | 56 / 40 |

Both geometry and driver sizing change across rows. This compares design points. It cannot isolate contact loss. Each receiver has two alternating PMOS-input StrongARM-style comparators, pre-discharge devices, cross-coupled NOR holding latches and output inverters. The 1.2 V clock drives a 2× inverter per pair of lanes, then two 5× stages for opposite phases. Each phase has 3 fF local wiring plus real gate loads. A single ideal source sets Vref to half the I/O rail. A ±25 mV reference perturbation on the light 2 Gb/s random case leaves at least 55 mV guard. This test does not characterize transistor offset.

For each rail, integrate −V × I over an integer number of cyclic payload periods with interpolated endpoints. W × ps yields pJ. Multiply by 1,000 then divide by both lanes’ combined bit count for fJ/bit. The gross `total_fJ` includes `tx_core` predrivers, `tx_io` output, `rx_core` comparators and held outputs, `rx_clk` local phase buffers, signed `vref` source work and, when present, `mux_core` buffers, odd-bit latch, select buffers and transmission gates. Multiplying fJ/bit by Gb/s and dividing by 1,000 gives mW per continuously active lane. Leakage during the active window is included. The [native first-byte trace](first-byte.csv) shows raw supply currents, negative when delivering energy.

The ideal input sources’ signed work appears in `ideal_*_fJ` separately. A real upstream driver must charge the corresponding gates. A lossless voltage source can recover charge, so its net work does not predict real clock or launch-driver cost. The Vref source also recovers charge and has negligible net work here. Regulator losses, reference bias, serializer phase source, a forwarded clock, framing, clock-off idle, clamps and full-array effects remain outside these totals. TT at 27 °C and short synthetic patterns establish neither BER nor process, temperature and mismatch yield.

## Reproduce

Use Python 3.12, [NumPy and Matplotlib](../../experiments/requirements.txt), curl and [ngspice 47](https://ngspice.sourceforge.io/docs.html). Run from this folder. The [shared model loader](../../reader-prototype/analog/analog.py) verifies four files from the [pinned ICsprout55 community adaptation](https://github.com/openecos-projects/icsprout55-pdk/tree/c8af27462417697b366abfd0d438295e0a8517e6/community/pr-58/model/ngspice) and uses a temporary SVT-only wrapper. The original negative Dvt0 warning remains in each CSV. Model files stay outside the project.

```sh
python link.py --workers 5
python launch.py --workers 5
python retime.py
python capture.py
python trace.py
python plot.py
python -m unittest -v test_link
```

The first three commands run the rate, sensitivity, launch and retiming experiments. The two additional simulation scripts repeat selected decks to regenerate the paired capture table and waveform. Allow several minutes on a multicore workstation. Execution time depends strongly on concurrent load. The unit tests read saved results and check replay order, transitions, units, energy sums, solver-step convergence, failure detection, paired output timing and native clock edges.
