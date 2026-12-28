# Fast-corner check of the striped 32-wire interface

[Both patterns](screen.csv) · [Launch bounds](launch.csv) · [Nominal random](random_475.csv) · [Nominal quantized](quantized_475.csv) · [Early random](random_385.csv) · [Early quantized](quantized_385.csv)

**At the usual 475 ps sample and 400 ps capture, FF arrives 39.99 ps too early.** Every bit decoded correctly. The timing failure is relative to the 270 ps minimum used for the predictive digital receiver. Advancing the observation point by 60 ps places both patterns inside the original digital window. The 40 ps advance has only 0.011 ps of early reserve, below meaningful solver precision.

| Sample / capture ps | First–last arrival ps | Min pad mV | Max slew ps | 270–430 ps screen |
|---|---:|---:|---:|---|
| 475 / 400 | 230.01–291.74 | 108.36 | 23.96 | Fail |
| 475 / 340 | 290.01–351.74 | 108.36 | 23.96 | Pass |
| 385 / 400 | 229.71–291.91 | 87.00 | 23.94 | Fail |
| 385 / 340 | 289.71–351.91 | 87.00 | 23.94 | Pass |

At 475 ps, FF analog power costs **125.86 fJ per random bit and 111.12 fJ per quantized bit**. The maximum apparent TX gate load was 1.282 fF rounded up. The buffered output reaches 9.2% above its rail. A passing arrival check leaves device reliability and real clocking open.

[Shifting the reference for TT and FF together](joint.csv) at the same 475 ps sample gives a common narrow capture interval of 337.95–360.01 ps. A 349 ps reference leaves roughly 11 ps to each bound. Under the wider window, 314 ps leaves 46 ps. These centers are calculated from the available waveform crossings and contiguous analog setup intervals. Neither is a calibrated hardware phase. The [slow, hot case](../README.md) still uses a separate 665 / 540 ps setting.

The [expanded OpenROAD check](../aperture/README.md) distinguishes missing the original input window from failing receiver timing.

## Electrical setup

Four independent ICsprout55 ngspice transients use the [prior gearbox fixture](../README.md) with FF transistors at 0 °C, 1.32 V core, 0.30 V line rail and a 0.77 V buffered output. Each runs a 512-bit [encoded window](../../../translation/windows.csv) across 32 wires at 2 Gb/s per wire. The first select is 1 ns after launch. The two sample settings are 475 ps, the earlier typical setting, and 385 ps from select. Supply-current integration includes the local phase buffers, divider, line and downshift. The replacement store, digital gearbox, receiver, clock distribution and inference remain outside this result.

[The 5 fF g15 launch report](../../gear/ports.csv) supplies phase-specific 50% arrivals and maximum slew. Its digital FF corner is 1.32 V at −40 °C. Use outward-rounded arrivals of 151–184 ps across phases and 30–70% ramps at half and full reported maximum as in the earlier sweep. The [predictive RX timing screen](../../../predictive/reader/guard.csv) uses 0.77 V at 0 °C. These are separate corner assumptions. A joined post-layout analysis at a common temperature remains open.

## Interpreting the clock shifts

Capture is a **digital analysis point** after the phase-3 reference strobe. Evaluate the original 400 ps delay and advances of 20–160 ps on each saved transient. Moving capture earlier by 20 ps moves every normalized arrival 20 ps later relative to the previous digital edge. The source circuit and integrated energy remain identical. Offset rows reuse the same 512 decisions per trace. The 25 mV pad guard, held logic levels, transition count, capture validity and 10–90% output slew remain part of the check.

The narrow window requires 270–430 ps normalized arrival and 5–50 ps slew. The wider window permits 270–500 ps and 5–100 ps. The [combined screen](screen.csv) takes the intersection over random and quantized traffic. At the 475 ps sample setting it also tests the same capture advance against [previous TT output times](../channel.csv) and the available contiguous TT setup reserve. This timing translation is a check on earlier waveforms. The physical clock recovery circuit, phase controls, adjustment error, calibration, skew, drift, overshoot tolerance and error rates remain unverified.

Run `python3 -B fast.py` and `python3 -B screen.py` using the [previous software and external PDK cache](../../../translation/README.md). Run `python3 -B test_fast.py` for offline validation. Each independent deck has its own SHA-256, shared across all nine re-evaluated capture delays.
