# Quarter-rate reader with in-band acquisition

[System study](../README.md) · [Power and payload](results.csv) · [Timing](timing.csv) · [Phase windows](ports.csv) · [Reports](logs/) · [Optional parity trailer](check/README.md)

**The 32-lane transmitter and receiver each pass the 500 MHz digital checks at both 55 nm library corners.** Each lane emits four bits per 2 ns clock period. The narrowest nominal slow-corner setup margin is 22.9 ps on TX. End-to-end operation still depends on the timing of all four analog phases and the recovered clock.

| Corner and pattern | Continuous TX + RX (mW) | Continuous pJ/bit | Target TX + RX (mW) | Target pJ/bit |
|---|---:|---:|---:|---:|
| Typical random | 2.163 + 1.988 | 0.0653 | 1.551 + 1.507 | 0.1439 |
| Typical correlated | 1.940 + 1.816 | 0.0591 | 1.478 + 1.450 | 0.1378 |
| Slow random | 1.623 + 1.496 | 0.0491 | 1.157 + 1.125 | 0.1074 |
| Slow correlated | 1.453 + 1.363 | 0.0443 | 1.101 + 1.081 | 0.1027 |

Power covers separate TX and RX layouts, including internal clocks, framing and output registers. Both clock trees run through idle. TX drives 2 fF per data bit, RX drives 5 fF per output bit. The [breakdown](power.csv) excludes external muxes, sample/hold circuits, line and clock drivers, phase generation, channel, memory and MAC. These exclusions matter when comparing to the [previous DDR endpoints](../../reader-recheck/digital/README.md). Voltage, temperature and process vary together.

## What crosses the wire

[The RTL](reader.v) accepts one complete beat per body cycle. A beat contains 32 four-bit lanes. The consumer treats one group of 17 beats as eight FP16 scales followed by sixteen W4 beats. Eight groups give 136 data beats per frame. Framing is agnostic to the scale values. The TX starts on in_valid and asserts in_ready only when consuming a payload. Hold data through any inserted escape. Dropping in_valid during a body emits an abort. There is no RX-side backpressure.

Only the phase-zero bits of lanes 0 through 15 form the 16-bit control tag. Lane 0 supplies the low bit. The early phase gives the decoder time to finish before the next 500 MHz edge.

| Tag | Treatment |
|---|---|
| 0xB294 | Start a frame. Also terminate any incomplete frame with rx_error. |
| 0xB295 | Escape the next body beat. |
| 0xB296 | Abort the frame. |
| 0xB297 | Forbidden during a frame. |
| Other | Discard during acquisition, otherwise deliver as data unless validating an escape. |

If the source data matches **any** control tag, TX first emits an escape. TX flips tag bit 2 in the following payload, which changes the tag to 0xB290–0xB293. RX checks that range and restores the bit. An invalid escape abandons the body. A new comma always restarts it. The decoder asserts rx_start on the first delivered beat and counts **delivered beats** to 136. Neither RX valid nor frame boundaries come from the testbench.

One comma costs 1/137 of wire time without collisions. For independent uniform phase-zero bits, a reserved tag occurs with probability 1/16,384. Every beat may collide for structured data. Then the body efficiency falls to 136/273. The [testbench](tb.sv) forces 136 consecutive collisions, including the marker itself. It also sends zero, all ones, repeated 0xA5 bytes, a source abort, a damaged comma, a malformed escape and an unexpected comma. Both [RTL](logs/rtl.log) and [gates](logs/gate.log) check 829 stress beats, 410 valid outputs, four starts and four expected error indications, including recovery.

This protocol assumes the receiver already knows lane order and the four clock phases. It reacquires **frame** boundaries. It cannot guarantee correction of slips, detect arbitrary data flips or retract earlier outputs. Applications requiring a commit decision need an integrity check and a way to discard speculative work. See the [separate XOR-trailer experiment](check/README.md).

## Throughput and activity

Five frames carry 87,040 body bits, of which 81,920 are weights. The deterministic traffic generator uses random nibbles or small signed values with a one-in-four chance of reusing the previous value. The scales use generated positive FP16 bit patterns. Neither trace happened to hit a reserved tag.

- Continuous replay takes 685 cycles, or 1.370 µs, for 63.533 Gb/s of body data and 59.796 Gb/s of weights.
- Target replay runs the same five frames and fills to 2,048 cycles with idle. That gives 21.25 Gb/s of body data and 20 Gb/s of weights per group. Sixteen groups give 340 Gb/s including scales.

The [activity audit](activity.py) clips a complete second periodic replay and checks the rising-edge count on both gate-level clocks. OpenROAD annotated every reported activity pin. Dividing total mW by delivered body Gb/s gives pJ/bit. The estimates use functional, zero-delay internal switching. Glitch power and real clock jitter require additional characterization.

## Physical boundary and timing

The [timed front-end model](front.sv) selects bits 0, 1, 2, 3 in order at 500 ps intervals, starting 1 ns after the launch edge. It holds the last two phases across the next launch edge. It uses 400 ps illustrative TX delay, 100 ps line delay, sample at +450 ps from select, and a 250 ps sample-to-output delay. RX capture is 400 ps after phase 3 sampling. That yields nominal input transitions 350 ps after the preceding core reference plus 500 ps per phase. This model checks bit ordering, alignment and framing. The analog circuits and their timing sweeps are separate.

| Endpoint | Cell area (µm²) | Typical setup / hold (ps) | Slow setup / hold (ps) |
|---|---:|---:|---:|
| TX | 1,561 | +549 / +131 | +23 / +36 |
| RX | 1,165 | +211 / +132 | +44 / +52 |

[The constraints](reader.sdc) include 50 ps setup and 20 ps hold uncertainty. Typical uses 1.2 V, 25 °C. Slow uses 1.08 V, 125 °C. At a nominal 50 ps input slew the TX output spans 301–401 ps typical and 529–698 ps slow, measured from the source clock. The nominal RX input delay spans 300–400 ps plus the phase index times 500 ps. Subtract hold slack from the early bound and add setup slack to the late bound to obtain each phase's allowable interval. The intersection after phase normalization is 160–611 ps typical and 243–444 ps slow. Individual entries in [ports.csv](ports.csv) include internal clock insertion, which can make a phase's upper limit exceed one period.

The separate [RX timing sweep](guard.csv) applies conservative envelopes around the analog handoff trials. At 270–335 ps normalized input delay with 19 ps slew, typical setup/hold slack is +284/+101 ps. At 270–430 ps and 34 ps slew, slow setup/hold is +18/+22 ps. These use 50% switching thresholds and 30–70% slew. They do not imply equal slack at a stricter analog threshold or across all package, jitter and mismatch conditions.

The two [layouts](route.tcl) have 73 and 70 µm square dies. Each goes through Yosys mapping, placement, CTS, global routing, then [slow-corner timing repair](ss_opt.tcl). Reports retain intermediate repair warnings. The final timing tables use the repaired databases with propagated clocks and estimated global-route parasitics. TX has 15 drivers and RX 14 drivers without annotated parasitics. Neither design has a final slew or capacitance violation. The estimates lack detailed extraction, manufacturing signoff and silicon measurements.

## Reproduce

From this directory run `sh rtl.sh` with Icarus Verilog alone. Run `python3 -B test_reports.py` to verify all five CSVs from the saved reports. The [optional checker](check/README.md) has a separate replay.

For the complete base implementation use Yosys 0.68+post, Icarus 13, OpenROAD dcf3613 and Python 3. Set OR_BIN when OpenROAD is outside PATH. The [fetcher](../../reader-prototype/digital/fetch_pdk.py) verifies the external ICsprout55 views.

```sh
export READER_PDK="$(mktemp -d /tmp/quarter-pdk.XXXXXX)"
python3 ../../reader-prototype/digital/fetch_pdk.py "$READER_PDK"
sh run.sh
```

The run leaves PDK links, intermediate netlists, databases and waveforms in the printed scratch directory. Only compact solver reports and CSV results are archived.
