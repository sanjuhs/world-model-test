# Can the digital receiver accept the early signal?

[540 OpenROAD checks](sta.csv) · [Capture intervals](align.csv) · [Fast 55 nm traces](../fast/README.md) · [Analog fixture](../README.md) · [Receiver](../../../predictive/reader/README.md)

**The fast transmitter left the original timing window. That alone does not establish a receiver failure.** At a 475 ps sample and 400 ps capture, the earliest fast trace reaches 230.01 ps after normalizing each phase. The original contract began at 270 ps. Rechecking the unchanged predictive receiver at 225–500 ps gives **+84.06 ps input hold at FF** and **−19.43 ps at SS** across the five slew settings. The 225 ps lower bound rounds the observed arrival down for this test. Independent cartridge and player corners matter.

We ran three OpenROAD processes over the same global-route database. The original 270–500 ps checks reproduce the archived slacks. Overall, 297 of the 540 combinations pass, with failure rows retained. These counts describe a deliberately chosen sweep. They have no yield interpretation.

| Allowed arrival ps | Worst setup / hold ps | Typical and fast sample / capture ps | Residual ps | Slow sample / capture ps | Residual ps |
|---|---:|---:|---:|---:|---:|
| 270–500 | +37.51 / +15.01 | 475 / 314 | 46.01 | 665 / 553 | 40.62 |
| 260–515 | +22.51 / +15.01 | 475 / 311 | 58.05 | 665 / 551 | 53.20 |
| 250–525 | +12.51 / +5.57 | 475 / 311 | 68.05 | 665 / 551 | 63.20 |

The middle row keeps more than 15 ps of setup and hold slack at every sampled receiver corner while increasing the allowable capture error. The residual is the distance to the nearer boundary of the common capture interval after rounding its center to 1 ps. Moving the digital reference changes the assigned input arrival. It does not change any analog waveform or billed energy. Bounds combine the observed 10–90% slews, arrival extrema and contiguous valid logic intervals on both traces per process. The hot, slow sample remains separately tuned. There is no phase generator or tuning circuit in this calculation.

The 53–58 ps are **conditional timing tolerances**. The nominal [clock study](../../clock/README.md) found a 90 ps shift for a 2% path length change. Source-tree skew and digital capture error affect different boundaries. Directly subtracting one from the other would be unjustified. Test skew at the analog multiplexer and sampling clocks, then check actual capture error, level-shifter overshoot, clock drift, package coupling and corner interaction. Source and receiver are simulated in separate processes and at different temperatures. This result does not establish joined timing or a bit error rate.

## Reproduce

Use the [predictive platform and build instructions](../../../predictive/reader/README.md) to obtain the 30 fF gated receiver. Set `ASAP` to that platform, `BOTH` to the external `both` build directory and `OR_BIN` to OpenROAD dcf3613. Run `python3 -B probe.py`, `python3 -B align.py` and `python3 -B test_aperture.py` here.

[The probe](probe.py) checks both netlist hashes and the original constraints. It changes only the two data arrival bounds in the [guard sweep](../../../predictive/reader/guard.tcl), retaining 500 ps phase spacing, 2 ns cycle, 50/20 ps uncertainty, 30 fF RX output loads and the 5, 19, 34, 50 and 100 ps input slew settings. [The alignment calculation](align.py) intersects allowable capture times across typical and fast transients, then separately across slow ones. The [offline tests](test_aperture.py) recompute the delay changes and enumerate 801 integer capture offsets per row.
