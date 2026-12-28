[Study](README.md) · [Frame format](digital/README_rtl.md) · [Original reader budget](../notes/reader-proposal.md)

# Building an eight-lane reader bench

**Budget about $2,927–3,527 for the first two-board rig.** Use it to check delivered throughput, framing, timing margin and errors on a fixed route and across a separable connector. Measuring the energy of the proposed single-ended CMOS link requires a second, calibrated fixture. No parts have been ordered or measured here.

## What to buy for the first rig

Indicative USD before tax. Catalog entries are price snapshots at small quantities, not binding quotes. Recheck stock, order minimums, delivery and board revisions before purchase.

| Item and purpose | Qty | Unit USD | Extended USD |
|---|---:|---:|---:|
| [Digilent Genesys 2, XC7K325T-2](https://digilent.com/shop/genesys-2-amd-kintex-7-fpga-development-board/?setCurrencyId=1), one transmitter and one receiver. Each includes a 12 V supply, programming cable and Vivado voucher | 2 | 1,183.00 | 2,366.00 |
| [Samtec ASP-134604-01](https://www.digikey.com/en/products/detail/samtec-inc/ASP-134604-01/2135099) FMC LPC plug, one per custom fanout | 2 | 14.70 | 29.40 |
| One separable joint, [Samtec QTH-030-01-L-D-A-K-TR](https://www.samtec.com/products/qth-030-01-l-d-a-k-tr) plus [QSH-030-01-L-D-A-K-TR](https://www.samtec.com/products/qsh-030-01-l-d-a-k-tr) | 1 pair | ≈12.10 | 12.10 |
| [TI INA228EVM](https://www.digikey.com/en/products/detail/texas-instruments/INA228EVM/13636659) current and bus-voltage monitor, one per endpoint | 2 | 74.84 | 149.68 |
| [TI-SCB](https://www.digikey.com/en/products/detail/texas-instruments/TI-SCB/18159104) controller shared by the two monitors | 1 | 67.38 | 67.38 |
| [Ohmite LVK12R050DER](https://www.digikey.com/en/products/detail/ohmite/LVK12R050DER/1632800), optional 50 mΩ four-terminal shunt for a dedicated low-current rail | 2 | 1.11 | 2.22 |
| **Catalog subtotal including optional shunts** | | | **2,626.78** |
| **Custom hardware allowance** | 1 lot | 300–900 | 300–900 |
| **Estimated first rig** | | | **2,926.78–3,526.78** |

The connector pair is budgeted at the sum of the two unit prices rounded individually to cents. Omitting the optional shunts gives a $2,624.56 catalog subtotal. The allowance covers two controlled-impedance fanouts, a matched fixed reference with its own plugs if needed, assembly, spares, passives, mounting jig, sense leads and input-sensing adapters. Obtain a fabrication and assembly quote from the routed stack-up. Excluded are engineering time, tax, shipping, instruments or rentals, the compression fixture and 55 nm fabrication.

**Price separately.** Request a quote for a real compression coupon such as a [Samtec Z-Ray dual-compression interposer](https://suddendocs.samtec.com/literature/samtec-silicon-to-silicon-guide.pdf#page=21), mating pad boards and an adjustable force fixture. Specify pitch, plating, operating force, return layout and required cycles. QTH/QSH can demonstrate repeated disconnection. Its geometry, wear and parasitics differ from a spring-contact disc. The final contact design needs its own characterization.

## Before releasing the boards

1. **Check the stack in CAD.** The [Genesys 2 manual, §15](https://digilent.com/reference/_media/reference/programmable-logic/genesys-2/genesys2_rm.pdf#page=23) identifies the carrier's 400-position ASP-134486-01 HPC socket. The [Samtec guide, p. 7](https://suddendocs.samtec.com/literature/samtec_silicon_development_guide.pdf#page=7) lists the proposed 160-position LPC male at a 10 mm stack height. Verify mating compatibility, orientation, standoffs, component clearance and the extra QTH/QSH stack. Offset the carriers on the jig so the fanouts can overlap without bending.
2. **Route nine 100 Ω differential pairs.** Use eight LA data pairs and one forwarded clock pair on clock-capable pins. Keep them within compatible HR clock regions. Check both boards' schematics and XDC pin maps, polarity, pair skew, lane-to-clock delay, adjacent returns, ground stitching and one receiver termination per pair. Connect signal grounds and keep the two boards' supply outputs separate. Check placement and deskew resources in Vivado before fabrication.
3. **Set both carriers with power off.** Select 2.5 V VADJ on JP6 for LVDS_25. Audit all other pins on the shared banks, update constraints and verify voltage before enabling drivers. The [manual, pp. 5–6](https://digilent.com/reference/_media/reference/programmable-logic/genesys-2/genesys2_rm.pdf#page=5) explains the default 1.2 V constraints and shared INA219 monitors. Power down before mating or reseating the fixture.
4. **Adapt the serial interface.** The study uses 1 GHz single-data-rate logic and a forwarded strobe. The FPGA target is 500 MHz double-data-rate LVDS, also 1 Gbit/s per lane. A 100 MHz word engine can feed ten bits per lane per slot through cascaded [7-series serializers and deserializers](https://docs.amd.com/api/khub/documents/IbGcnPFe6eF19RHma_Y~IA/content#page=166). Add training, word alignment, per-lane delay and explicit clock-domain crossings. Verify both edges and close timing with real I/O constraints. [AMD DS182, Table 17](https://docs.amd.com/api/khub/documents/BhulK6GRrzUpQYw0lzrnMA/content#page=14) gives a 1,250 Mbit/s HR DDR reference for the −2 speed grade under its specified conditions. The connector and board still require testing.

## What the LVDS fixture can establish

[AMD DS182, Table 12](https://docs.amd.com/api/khub/documents/BhulK6GRrzUpQYw0lzrnMA/content#page=11) gives a typical differential output of 350 mV into 100 Ω. With all nine pairs continuously driven, the terminating resistors alone would dissipate approximately **9 × (0.350 V)² / 100 Ω = 11.025 mW**. This estimate exceeds the original 7.8125 mW incremental slice allowance even before driver and receiver costs. A quiet but driven LVDS line can still draw static current. Subtracting quiet power hides that cost, so retain both readings. Do not add the termination estimate to rail measurements that already supply it.

Use the rig for data integrity, reproducible traffic and relative fixture comparisons. To validate single-ended energy, use characterized low-swing CMOS drivers and receivers on isolated rails with a representative pad, ESD, clock and package path, or build a test chip. Measure the actual compression joint and fixed route with a calibrated network analyzer and de-embed the launches. Use those S-parameters and endpoint models to update simulation before extrapolating to the full array.

## Matched measurement protocol

- **A, local.** Exercise equivalent source, checker and sink work locally. Keep both boards powered. Record the clock and driver enables for each state.
- **B, fixed.** Use the same endpoints and a continuous copper reference matching the removable route's length, stack, vias and returns as closely as possible.
- **C, removable.** Insert the QTH/QSH joint. Repeat with the compression coupon as a separate condition. Record alignment, force, temperature and insertion count. C − B includes any residual layout differences. C − A includes the whole incremental transfer path. Never add the two differences.

Replay identical [random and correlated payloads](../experiments/data/slice_payloads.csv) in each fixture. Check the complete received sequence against an independent expected stream, including headers, idle slots, ordering and missing words. Inject known faults first to prove the counters. The frame header alone cannot detect arbitrary payload corruption.

| Traffic schedule at 1 Gbit/s per lane | Occupied slots per 512 | Expected verified payload if clean |
|---|---:|---:|
| Clock running, quiet data | 0 | 0 |
| Weight-only reference | 400 | 5.0000 Gbit/s |
| Weights plus 6.25% scales | 425 | 5.3125 Gbit/s |
| Continuous frames | 512 | 6.4000 Gbit/s |

Each occupied slot delivers 64 useful bits in 10 ns. Use elapsed wall time including stalls. Count unique, correctly delivered payload bits once. Exclude headers and duplicates from the denominator while retaining the energy of failed transfers. Count raw errors separately per lane. For an initial [95% zero-error screen](../notes/reader-proposal.md), check 3 × 10¹² raw bits per lane continuously, about 50 minutes at 1 Gbit/s. This assumes independent errors at fixed conditions. Repeat across temperature, timing phase, reseating and wear.

### Measure both ends

Use the [capture template and paired energy reducer](measurement/README.md) to integrate calibrated samples and estimate repeatability.

1. Use different I²C addresses for the two INA228EVMs on one TI-SCB. [TI's guide, §4 and pp. 17–18](https://www.ti.com/lit/ug/sbou241e/sbou241e.pdf#page=7) covers multiple identical boards and external shunts. Use Kelvin sense leads across the existing rail shunts where accessible after checking the board revision and monitor loading. For a new low-current rail, check range, dissipation and voltage drop first. At 100 mA, 50 mΩ drops 5 mV. Keep these optional shunts off the high-current board and core feeds.
2. With two channels, capture one rail at both endpoints per run. Repeat for board input, VADJ and FPGA core using the same trace. Use suitably rated input adapters for total board draw. Report each boundary separately. The board input already includes downstream regulators and rail loads. A shared VADJ reading includes other consumers. Neither reading isolates ASIC I/O.
3. Calibrate against a known load. After warm-up, bracket each active run with matched quiet windows, alternate B–C–C–B blocks and repeat A throughout. Capture long, synchronized windows with recorded sample interval, averaging and clock state. These monitors measure average energy over windows. Use an oscilloscope for edge timing, skew and supply transients.
4. For each boundary integrate both endpoints' voltage times current over the same window. Divide summed joules by verified bits for gross J/bit. Subtract matched quiet watts times elapsed seconds before dividing for incremental J/bit. Report quiet watts separately when no bits move. Compare gross and incremental results at equal verified rates. Include shunt calibration, offset, drift, time alignment and between-run scatter in the uncertainty. Report unresolved differences as bounds.

The [original budget](../notes/reader-proposal.md) allows 7.8125 mW for 5 Gbit/s. Holding that allowance at 5.3125 Gbit/s leaves 1.471 pJ per delivered bit. The [component model](../experiments/README.md) uses a separate fixed-power assumption. Apply one budget at a time. A power claim needs a measured single-ended C − A upper bound including allocated shared costs, alongside verified throughput and timing margin.
