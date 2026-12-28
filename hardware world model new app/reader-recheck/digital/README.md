# Paired digital endpoints for a DDR link

[Recheck](../README.md) · [Original layouts](results.csv) · [Slow-corner repair](eco.csv) · [Port timing](interfaces.csv) · [Reports](logs/)

**At 1 Gb/s per lane, the repaired 32-lane core passes the stated digital timing and electrical checks at both library corners.** At 2 Gb/s it passes only at the typical corner. None of the layouts meets 3 Gb/s. These are simulated digital endpoints. A complete link also has to satisfy the opposite-edge serializer and sampler timing.

| 1 Gb/s per lane, typical | Cell area (µm²) | Target random / correlated (mW) | Target random (pJ/bit) | Continuous random (pJ/bit) |
|---|---:|---:|---:|---:|
| 16, gated | 2,840 | 2.498 / 2.409 | 0.235 | 0.171 |
| 32, gated | 5,450 | 4.793 / 4.607 | 0.226 | 0.166 |
| 32, ungated | 5,970 | 4.424 / 4.274 | 0.208 | 0.154 |
| 64, gated | 11,680 | 10.504 / 10.073 | 0.247 | 0.182 |
| 32, gated after slow repair | 6,097 | 4.912 / 4.699 | 0.231 | 0.172 |

The [earlier 32-lane implementation](../../reader-optimization/digital/README.md) estimated 12.424 mW at 21.25 Gb/s with random data. At that same throughput the repaired core estimates 4.912 mW, about 60% lower. This comparison mixes changes to clocking, protocol, buffering, floorplan and the endpoint boundary. It excludes the cost of the new external DDR functions.

The 32-lane gated control failed at the slow corner even at 1 Gb/s, with −76.5 ps hold slack and 92 slew or capacitance violations. Repair adds 647 µm² of cell area. For the repaired layout, each result below covers the same two digital endpoints and 32 lanes. The forced 2 Gb/s slow activity is shown for comparison only.

| Lane rate and corner | Setup / hold slack (ps) | Electrical violations | Target random / correlated (mW) | Continuous random / correlated (mW) |
|---|---:|---:|---:|---:|
| 1 Gb/s typical | +1,047 / +107 | 0 | 4.912 / 4.699 | 5.493 / 5.163 |
| 1 Gb/s slow | +194 / +15 | 0 | 3.695 / 3.533 | 4.140 / 3.888 |
| 2 Gb/s typical | +47 / +107 | 0 | 9.823 / 9.398 | 10.985 / 10.325 |
| 2 Gb/s slow | −806 / +15 | 0 | 7.383 / 7.058 | 8.273 / 7.768 |

## What the circuit does

For lane rate R, [the RTL](reader.v) uses separate R/2 TX and RX rising-edge clocks and an aligned R/8 TX word clock. At 2 Gb/s these are 1 GHz and 250 MHz. Each TX word register holds eight bits per lane. A one-hot phase ring selects bits 0/1, 2/3, 4/5 and 6/7 in turn. TX presents both bits together on a rising edge. The RX uses four selectively updated pair banks as its word register. The external R/8 consumer samples it on the edge that starts the next word, before the first bank changes. The consumer clock is virtual in STA. No second RX word copy is priced.

The five integrated gates enable one TX word bank and four RX pair banks. TX output registers, phase rings and root clocks remain active through idle. The ungated build uses feedback multiplexers for the same enables. The [gate traces](audit.py) count 425 or 640 rising edges on each gate output, 2,560 on each fast clock and 640 on the TX word clock. Each trace has complete activity annotation. OpenSTA reports the same clock-network switching component at the two duties despite those different pulse counts. Treat the reported power as a tool estimate. The ungated layout's lower estimate cannot establish a physical benefit to removing gates. No independent clock-sleep savings were deducted.

The target replay schedules **425 consecutive occupied words followed by 215 idle words**, with 8 payload bits per lane in each occupied word. The active fraction 425/640 equals the prior 425/512 × 8/10 payload fraction. Continuous replay uses all 640 words. No recurring byte header, in-band valid or guaranteed framing is included. The prearranged schedule supplies both enables and the reset alignment. Idle TX sends zeros. Real acquisition, wake-up, retraining, backpressure, error control and interrupted transfers would add cost.

[The testbench](tb.sv) reuses the [archived stimuli](../../experiments/data/slice_payloads.csv), repeated in eight-lane groups. Correlated synthetic bytes are labeled quantized. It checks every launched bit pair, including idle, then checks the assembled active words through an ideal even-first, odd-second loopback. The loopback registers the pair for a deterministic two-fast-cycle simulation latency. Its delay represents no physical macro guarantee. The scoreboards run at RTL and on the final gate netlists without delays. The Icarus model of each integrated gate uses a transparent-low latch and AND because its library timing-check signals are undriven in functional mode.

[Activity processing](activity.py) crops the warmed periodic VCD to 640 words, then rescales timestamps for 1, 2 and 3 Gb/s with at most 0.5 ps rounding. Identical event order is intentional. There is no SDF glitch or error simulation. The nominal payload is lanes × R × active fraction. Total digital mW divided by this rate in Gb/s gives pJ per delivered bit. A row with timing_ok equal to zero reports forced activity only.

## Interface and timing limits

[Constraints](reader.sdc) allow 50 ps setup and 20 ps hold uncertainty. The two ends have unrelated clock groups, while the word and pair clocks within an endpoint are synchronous. A full-cycle TX macro handoff assumes 200 ps setup, zero hold and 2 fF per paired output. RX paired inputs nominally change 300–400 ps after the preceding RX reference edge. The output word drives 5 fF per bit. The [port reports](interfaces.csv) give extrema relative to the **source** fast clocks. They include propagated internal clock insertion. For the 2 ns reference period, RX setup is 2 ns minus 0.4 ns minus reported setup slack. Hold is 0.3 ns minus reported hold slack. A negative setup permits the input to settle after the external reference edge because the internal capture clock arrives later.

| 32 gated, before and after repair | TX earliest / latest (ps) | RX setup / hold (ps) |
|---|---:|---:|
| Typical | 257 / 409 | 155 / 136 |
| Slow | 452 / 703 | 291 / 213 |

A direct same-cycle analog mux must tolerate the TX arrival **relative to its own select edge**. Subtract the physical select-clock path delay and check the resulting range against the analog simulation. A registered macro instead needs another pair of storage elements per lane. Neither implementation is in the power here. If RX data starts changing 150 ps after the reference edge, the typical gated hold margin is only 14 ps and slow misses by 63 ps at that alignment. Deskew must preserve setup as well as hold. This check is separate from the nominal digital pass.

All estimates cover both digital endpoints combined in a single implementation with independent clock trees. Off-core muxes, dual-edge sampler and retiming, forwarded clock, clock generation, deskew, level translation, pads, line loads, termination, memory, controller and consumer are excluded. Placing both halves together also leaves the actual two-die floorplan and pin constraints open.

## Reproduce

Use the [verified external PDK fetcher](../../reader-prototype/digital/fetch_pdk.py), Yosys 0.68+post, Icarus 13, Python 3 and OpenROAD dcf3613. Set OR_BIN if the OpenROAD binary is outside PATH.

```sh
export READER_PDK="$(mktemp -d /tmp/ddr-pdk.XXXXXX)"
python3 ../../reader-prototype/digital/fetch_pdk.py "$READER_PDK"
sh run.sh
```

[Build](build.sh) and [placement](route.tcl) use 1.2 V, 25 °C typical cells at 2 Gb/s. The temporary LEF treats gate output ECK as a signal so the router finds the driver. CTS names all physical clocks including gated branches. The warnings about the virtual consumer clock are expected. The [slow repair](ss_opt.tcl) starts from the gated 32-lane database, optimizes at 1.08 V, 125 °C, 1 Gb/s and preserves the original layout as a control. Voltage, process and temperature vary together. Both corners use the same estimated global wires. Driver parasitics are incomplete, as recorded at the top of each report. The results have no detailed extraction, pad ring, package or physical signoff.

The flow runs four single-threaded layouts in parallel and writes intermediate PDK views, netlists and VCDs only in scratch space. The CSV reports pin-level slew and capacitance violations separately. Intermediate repair warnings are retained. Final setup, hold and electrical checks govern timing_ok. Run `python3 -B test_reports.py` to compare all CSV rows with the archived reports without the PDK.
