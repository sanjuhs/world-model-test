# Keeping each storage-side serializer at 55 nm

[Array results](channel.csv) · [Change from the two-converter interface](delta.csv) · [Launch envelope](launch.csv) · [Input charge](charge.csv) · [Load summary](loads.csv) · [Netlist generator](gearbox.py)

A lane's [gearbox](../gear/gear.v) provides four bits every 2 ns. Running it at the transmitter's 55 nm supply removes the low-to-high converter ahead of the analog multiplexer. The wire still swings between 0 and 0.30 V. A 55 nm comparator, latch and [buffered downshifter](../../translation/README.md) restore 0.70 V for the player's predictive receiver, with 0.63 V at the SS screen. The cartridge contains storage and readout only.

**Removing TX level conversion saves only 0.059 mW per group on nominal random traffic at a 196-cycle period.** The larger benefit is electrical. The biggest of 992 input charge measurements is equivalent to 1.205 fF at TT, leaving 3.795 fF for a local route under a 5 fF pin budget. The [earlier mixed-process TX](../../translation/pins.csv) left just 0.856 fF at TT. Neither route is physically extracted.

| Encoded window | Analog fJ/raw bit | Change, fJ/raw bit | Peak input fF | Minimum pad margin mV | Latest arrival ps | Max slew ps |
|---|---:|---:|---:|---:|---:|---:|
| TT random | 101.867 | −1.300 | 1.205 | 75.58 | 367.90 | 39.55 |
| TT quantized | 89.290 | −1.243 | 1.205 | 74.60 | 367.95 | 39.54 |
| SS random | 80.827 | −1.052 | 1.125 | 30.95 | 464.80 | 91.25 |
| SS quantized | 71.437 | −1.004 | 1.125 | 26.99 | 472.38 | 91.35 |

All 2,048 simulated bit decisions passed the wide timing and pad checks. The SS rows exceed the earlier nominal 430 ps and 50 ps bounds. Quantized SS has only 1.99 mV of pad margin above the required 25 mV. The held output briefly reaches 10.2% above the lower supply. The receiver's voltage tolerance is unverified. The original model's negative Dvt0 warning is retained in [the results](channel.csv).

The [additional FF test](fast/README.md) crosses the original 270 ps arrival bound. The [expanded receiver check](aperture/README.md) tests earlier data against each independent player corner and gives two candidate timing settings.

## Comparison and load accounting

[The reference](../../translation/encoded.csv) uses 0.70 V digital logic at both endpoints and two converters. This test restores the native pair of inverter stages at the multiplexer input, drives them from the [55 nm output timing reports](../gear/ports.csv), and leaves the receiver unchanged. The change in analog power includes both the circuit and input waveform changes. It excludes digital launch energy. Positive deltas mean higher energy than the original two-converter circuit.

* At full activity, 32 wires × 2 Gb/s gives 64 Gbit/s. Multiply fJ/raw bit by 0.064 for mW. The 163- and 196-clock delta columns multiply this change by 138/period and assume unchanged quiet power. If a whole-system calculation holds idle fixed, retain the [translated quiet case](../../translation/array.csv) as an approximation. The old and translated TX input arrangements differ by only 0.0016 fJ/slot at clocked idle in the [earlier paired comparison](../../translation/paired.csv). This run does not simulate idle again.
* For each toggling gearbox pin, integrate signed source current in the 2 ns centered on that transition. Multiply by the direction and divide by the logic supply to estimate the effective gate capacitance. [Per-edge values](charge.csv) include coupling to the active downstream path. Using the ideal ramp's signed work as a separate power term would misprice a CMOS output and duplicate loading already charged at the 5 fF gearbox boundary. [The remaining load budget](loads.csv) must cover real local wiring and further parasitics.
* Add the 55 nm gearbox's digital power once per stripe. It replaces the predictive frame transmitter. Keep the predictive digital receiver cost once per group. This test omits ROM reads, distributed clocking, link training, package parasitics outside the assumed contact model, level control, ESD circuitry, digital recovery, inference and power conversion.

## Stimulus and verification

1. Reuse the exact four-word [encoded windows](../../translation/windows.csv) in both directions of the comparison. The [staggered ROM schedule](../offset.csv) has matching complete active-stream hashes. In phase p on lane j the source is bit 4j + p. Four digital words therefore send 512 physical bits. Two warm-up quartets and look-ahead flank the repeating window. No burst boundary or cold start is characterized.
2. The [g15 and g30 layouts](../gear/timing.csv) pass 5 fF timing in TT, SS and FF. Per phase, round their earliest and latest arrivals outward to whole picoseconds, spread 32 launches uniformly over that interval, and use the maximum reported transition rounded up. The 55 nm Liberty views specify 30–70% slew and a 0.5 library derating factor. To cover sensitivity to slew interpretation, half the lines at each phase use half the reported maximum as the 30–70% interval, the other half use the full maximum. The full linear ramp is that interval divided by 0.4. These two slew settings share one array. Their mix has no statistical interpretation. Even the latest SS source ramp finishes 301 ps before the first select. This figure precedes multiplexer propagation.
3. TT uses 1.20 V and 27 °C. SS uses 1.08 V and 125 °C. [Exactly the earlier analog model](../../analog/README.md) drives the low-swing wires, shared reference, deterministic offsets, coupling and comparator clocks. Require ≥25 mV signed input margin around evaluation, matching decisions at the delayed check, valid levels at capture, expected pin crossings, arrivals of 270–500 ps after subtracting phase × 500 ps, and 5–100 ps output slew measured at 10–90%. The [digital sensitivity study](../../predictive/reader/guard.csv) covers the wider RX timing window at a 30 fF output load. The analog output already drives 10 fF per digital RX input. Peak digital input capacitance is 7.18 fF, leaving only 2.82 fF for a physical connection.
4. This remains a shared 32-wire electrical fixture. Distributing 32 launch sources around real ROM stripes would need clock fanout, skew compensation, physical gathering, power delivery and realistic cross-die wiring. Their cost and tolerances are unknown. Pin amplitudes can exceed the receiver supply, so the timing checks do not qualify reliability. Explicit clock trees in the fixture are unchanged and do not establish the cost of distributed TX clocking. A few deterministic waveform windows cannot establish BER or worst-case yield.

## Recreate

Use Python 3.12 and NumPy 2.2.6. For full simulations install ngspice 47 and use the [pinned external model cache](../../translation/README.md). The four decks and verified ICsprout55 files remain in temporary scratch. Run these commands here.

```sh
python3 -B gearbox.py
python3 -B reduce.py
python3 -B test_link.py
```

The last command alone validates the stored evidence without ngspice. It checks each netlist hash, the source trace, all recorded gate charges, timing envelopes, supply sums and duty-factor units.
