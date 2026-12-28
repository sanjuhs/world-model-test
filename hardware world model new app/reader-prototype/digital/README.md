[Reader overview](../README.md) · [RTL and protocol](README_rtl.md) · [Timing data](results/timing.csv) · [Power data](results/power.csv) · [Run logs](results/logs/)

# A routed ICsprout55 reader

The digital design implements an eight-lane transmitter and receiver with a forwarded clock, framing check and a 64-bit memory-side handshake. **At the typical corner the routed design meets the two clock domains' separate 1 GHz constraints. It fails at slow, hot conditions.** The frequency applies to the internal serialization logic. Establishing timing across a real removable joint still requires a channel model and receiver timing validation.

![Detailed routing derived from the final DEF](results/routing.png)

## What ran

1. [Icarus regression](test.sh) checked reset, backpressure, idle slots, framed words and injected errors using the two archived payloads. The [RTL contract](README_rtl.md) distinguishes the external checker from hardware error detection. No memory macro, inference or error-correcting code is in the RTL.
2. [Yosys synthesis](synth.ys) mapped to 769 cells including 205 flip-flops, with 2,306.92 µm² total cell area. [OpenROAD](route.tcl) placed both endpoints in one 92 × 92 µm analysis floorplan with 152 signal port bits. They connect via the testbench, so routing never shorts the channel. Combining them in a common floorplan is an approximation to the endpoints on separate devices. The floorplan excludes a pad ring and is not a die-size estimate.
3. In the installed OpenROAD build a clock inverter driving only the forwarded output port caused an initial CTS crash. A physical BUFX2H7R output buffer supplies a cell sink and remains in every reported result. CTS covers both register trees. Warnings about zero or one sink on output-only branches are expected. After placement, CTS, hold repair and global routing, typical setup slack was **−27.2 ps**. [Incremental repair](optimize.tcl) resized 15 cells, inserted four buffers and swapped two pins. The reported +48.8 ps meets the stated constraint but misses a deliberately higher 75 ps optimizer target. That accounts for the remaining optimizer warning.
4. The [final log](results/logs/optimize.log) records the detailed router reducing 213 reported violations to zero. Final cell area is about 2,777 µm², with 920 instances, 974 routed nets and 3,432 vias. [DEF parsing](route_summary.py) counted 16.0624 mm of centerlines, matching the router's rounded detailed total. See [layers](results/layers.csv) and [per-net lengths](results/wires.csv). The separate global-router summary omits some geometry. OpenROAD skipped unsupported LEF58 enclosure forms. There is no foundry DRC, LVS, power grid, fill, electromigration, IR drop or GDS signoff here.
5. [Gate simulation](gates.sh) used the PDK's functional Verilog and the same scoreboard. The pre- and post-detail gate netlists compare byte-for-byte. Icarus produced zero-delay switching traces from the actual buffered netlist. No SDF delays, glitch power, metastability or analog feedback enter those traces. [The comparison](results/logs/crosscheck.log) checks the serialized TX and RX buses against the ngspice stimulus for all 149,920 wire bits per bus across four runs.
6. [OpenSTA within OpenROAD](analyze.tcl) timed the repaired netlist with propagated clocks and read each matching VCD under `tb/dut`. Every one of 3,415 pin activities was annotated. The 22 unannotated *parasitic* drivers in the reports are unloaded CTS dummy outputs named clkload*/Y. Their input loading remains. No driver was partially annotated. [Scoreboard counters](results/verification.csv) include failed words, while the power runs use clean traffic.

## Timing and interconnect uncertainty

The [constraints](reader.sdc) use a 1 ns period, 50 ps setup and 20 ps hold uncertainty. The RX interface assumes data changes 0.4–0.6 ns after the receiver's reference edge. Independent launch and capture clocks deliberately exclude the off-chip flight from timing paths. Read the TX output and clock paths in the [TT report](results/logs/global_tt.log) alongside the [skew sweeps](../analog/README.md). The assumed arrival window cannot guarantee that all physical launches meet the receiver. The slow case has violations inside the receiver itself.

**Link-to-logic timing sensitivity.** The TT launch path to a data output reaches 342 ps, compared with about 179–192 ps of forwarded-clock insertion. The [electrical sweep](../analog/results.csv) includes a conservative 165 ps data shift and 25 fF receiver load. Its shortest observed receiver lead on the removable path was 313.44 ps in two eight-frame replays. The DEF centerline estimates for receiver data inputs alone span 12.7–20.5 fF before pin loads. Using a uniform 25 fF here is a sensitivity point. We rounded the corresponding latest arrival up to 687 ps after the preceding reference edge and [reran TT timing](results/logs/rxcheck.log). Worst input setup slack fell from +103.6 ps at 600 ps arrival to **+16.6 ps** at 687 ps. At 800 ps it fell to −96.4 ps. The 400 ps early bound was held fixed. These are separate stimulus and STA screens. No measured jitter, extracted package or lane deskew model is available.

| Liberty | Voltage | Temperature | Setup | Hold | Result |
|---|---:|---:|---:|---:|---|
| Typical | 1.20 V | 25 °C | +48.8 ps | +41.6 ps | Pass |
| Fast | 1.32 V | −40 °C | +118.1 ps | +42.3 ps | Pass |
| Slow | 1.08 V | 125 °C | −875.9 ps | +27.6 ps | Fail |
| Slow at 500 MHz SDR | 1.08 V | 125 °C | +124.1 ps | +27.6 ps | Slew and capacitance limits still fail |

The [500 MHz check](results/logs/slow_500.log) shifts sampling by half the longer period. This rate carries only 3.2 Gbit/s with the same SDR protocol at full occupancy. The [FPGA bench](../bench.md) instead uses both edges at 500 MHz. Slow-corner simulations at 1 GHz describe attempted activity only. Repair the high-fanout phase controls, buffer the slow outputs and close timing across corners before relying on them.

The primary **global** case uses OpenROAD's in-memory global-route RC estimates with the PDK's LEF area, edge and resistance coefficients. All three cell corners use the same interconnect estimate. The cell filenames' RC qualifiers do not supply corner-specific wire extraction. The **length** sensitivity retains the global tree topology but rescales each net's distributed C and R to its final DEF centerline geometry. [The script](length_rc.py) uses the sum of explicit capacitor entries, since the original SPEF's declared totals differ from that sum. The [comparison](results/logs/length.log) records 4.012 pF declared, 3.495 pF explicit and 3.070 pF length-based across all nets. Neither method captures coupling, actual via resistance, endpoint extensions or full post-layout extraction. The TT random target changes from 5.023 to 4.784 mW and the slow-corner failure persists.

## Power at 1 GHz

| TT waveform | Verified payload | Digital power | Gross energy |
|---|---:|---:|---:|
| Clocks running, idle slots | 0 | 4.096 mW | Undefined |
| Random, target | 5.3125 Gb/s | 5.023 mW | 0.945 pJ/bit |
| Correlated four-bit, target | 5.3125 Gb/s | 4.824 mW | 0.908 pJ/bit |
| Random, full | 6.4 Gb/s | 5.191 mW | 0.811 pJ/bit |
| Correlated four-bit, full | 6.4 Gb/s | 4.953 mW | 0.774 pJ/bit |

For random target traffic, sequential cells consume 2.878 mW, combinational cells 0.570 mW and clock networks 1.574 mW. These groups partition the total. The same total can be decomposed into 3.469 mW internal, 1.554 mW net switching and 0.189 µW leakage. Clock-on idle exceeds leakage by orders of magnitude. Subtracting idle isolates data-dependent work and cannot remove clock power from the physical bill.

TX ports drive 2 fF per output to proxy the first driver input. External pF loads occur **only in ngspice**. Other digital outputs assume 5 fF internal loads. Input sources and most host circuitry are outside this boundary. The RX analog output fanout is separately approximated at the join. Actual interconnect and pin capacitances must replace those proxies for a circuit-level timing and power closure.

## Run the digital flow

Tested with Python 3.12.13, NumPy 2.2.6, Matplotlib 3.10.3, Yosys 0.68+post (c12172fbae8af5e20f6fb52e3d4e92d56ed587b6), Icarus Verilog 13.0 and OpenROAD dcf36133a369abc8f3c5e5738cd4d82e4903c0e0 with its embedded OpenSTA. The digital run calls the [analog stimulus generator](../analog/analog.py) for comparison but does not launch ngspice.

```sh
# With those binaries on PATH, run from digital/
./run.sh
```

Set `OR_BIN` to an absolute executable if needed. Use absolute external paths for `READER_PDK` (cache) and optionally `READER_RESULTS` (report destination). [run.sh](run.sh) prints a fresh temporary work path for the VCDs, ODB, SPEF, DEF, gate netlists and original logs. The checkout receives only compact reports and a plot. [collect.py](collect.py) removes local paths and trailing whitespace from published logs. Tool revisions and placement heuristics can change the numbers.

[fetch_pdk.py](fetch_pdk.py) pins SHA-256 hashes for the ICsprout55 [7-track revision](https://github.com/openecos-projects/icsprout55-pdk/tree/67fd9a90d631d7c6bacaf05307f252400e41a1c9) and [v1.10.103 RVT Liberty release](https://github.com/openecos-projects/icsprout55-pdk/releases/tag/v1.10.103). It retrieves only the two matched `_ecos` LEFs, functional Verilog and one compressed RVT NLDM archive, extracting three corners. The [integration notes](https://github.com/siliconcompiler/lambdapdk/blob/main/lambdapdk/icsprout55/README.md) explain the pin-access choice. The transistor-model study uses a different ICsprout55 release. There is no evidence that these views form a single characterized signoff kit.
