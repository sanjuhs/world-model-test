# Physical cost of the activation selector

[One shared read](../README.md) · [Timing](timing.csv) · [Activity and power](power.csv) · [Engine timing](engine/README.md) · [Player sensitivity](budget.csv) · [Selected slow-corner report](slow.log)

**The estimated selector cost alone consumes about 32 mW of input across 48 groups.** The repaired digital selector uses 0.9425 mW active and 0.2803 mW clocked idle at typical process. Its incremental cost is 0.0443 pJ per source bit, before SRAM. With the specified load the slow setup margin is just 10.5 ps. At 15 fF the same block misses setup.

## What was implemented

Yosys mapped [share.v](../share.v) to ICsprout55 H7CR cells. OpenROAD placed it in a 110 µm square, built its clock tree, repaired timing and estimated parasitics from global routing. The original design used 2,149 µm² of cell area. At 8 fF per output, slow setup failed by 402 ps and seven library pin checks failed. The second implementation used 2,828 µm² after slow-corner repair.

| Repaired block, 8 fF | Setup / hold, ps | Clocked idle / active, mW | Incremental pJ/read bit |
|---|---:|---:|---:|
| Typical, 1.20 V, 25 °C | 637 / 35 | 0.280 / 0.942 | 0.0443 |
| Slow, 1.08 V, 125 °C | 10.5 / 26.5 | 0.212 / 0.727 | 0.0345 |
| Fast, 1.32 V, −40 °C | 866 / 32 | 0.377 / 1.239 | 0.0576 |

The [6 ns constraints](share.sdc) use 50 ps setup and 20 ps hold uncertainty. The [sweep](estimate.tcl) sets 150 ps transition on the three request inputs. Data arrives 100–500 ps after launch with 50 ps transition. A second test permits 1.1 ns latest arrival. The outputs must reach the arithmetic engines in the 100–1,500 ps window. Request arrival is 100–3,500 ps and read enable reserves 750 ps for the upstream interface. The slow 8 fF data bypass arrives at 733 ps, or 1,333 ps in the delayed test. The selection path from a lag register reaches 1,440 ps. The slow request path reaches read enable at 4,282 ps.

**Limits and failures.** The screen requires nonnegative setup and hold, no library slew or capacitance violations and ≤200 ps slew on the latest path reported at each of 288 outputs. The optimizer used a separate 180 ps internal transition target. Sixty pin checks still missed that tighter target, peaking near 210 ps. The [log](slow.log) preserves those failures. At 15 fF slow setup misses by 5 ps even under the library screen. Seven drivers lack RC annotation. Activity was annotated separately on all 2,653 pins of the repaired netlist. No extracted joint routing, glitch delays or physical memory are included.

The [receiving engine](engine/window.csv) passed the revised window in nine corner and slew trials. Reducing the lower arrival bound to 50 ps caused three hold failures. Its request reached the feeder boundary in 0.448–3.249 ns before interconnect. Engine activation inputs showed 2.03–6.13 fF before external wiring. A common clock tree and the real placement of all nine engines still need checking. The feeder requires a prefetched 96-bit source that remains valid until accepted. The path from read enable through a physical SRAM to the next data word is open.

## Activity and system accounting

Each gate netlist replaced only the selector in the [nine-engine functional test](../replay.sv). Both matched all 12 RTL runs, including the escape-heavy failures of the direct broadcast alternative. The power window spans 548 slow cycles, or 3,288 ns, starting just before the first accepted read. The active denominator is 512 reads × 96 bits = 49,152 bits. The three destinations receive 147,456 bits. Random and correlated weight runs have identical timing and use the same activation words, so their selector powers agree. The quiet run has a running clock, zero inputs and zero reads. We subtract it from active power before dividing by 14.949 Gb/s, then add idle power over the whole response separately.

The [budget](budget.csv) tests a **hybrid** design. It retains the aggressive mixed-node targets elsewhere, substitutes this 55 nm selector at typical process and separates SRAM cost. It starts with the [serial draft case](../price.csv) with 0.10 pJ/write bit and zero local read cost, so steering is counted once. If the MAC or group clock allowance already covers part of this hardware, only the uncovered part should be added. A 0.15 pJ/bit memory-only read is a sensitivity value.

| Groups | Tokens/s | Input before local RAM reads | Maximum RAM pJ/read bit | With 0.15 pJ/read bit |
|---|---:|---:|---:|---:|
| 48, 8B | 112.73 | 0.928 W | 0.184 | 0.987 W |
| 52, 8B | 121.14 | 0.989 W | 0.025 | 1.053 W |
| 64, 8B | 146.18 | 1.171 W | Over budget | 1.247 W |
| 96, 14B | 124.02 | 1.663 W | Over budget | 1.777 W |

At 48 groups, 13.45 mW idle plus 15.66 mW incremental selector cost at the rails becomes 32.35 mW input at 90% conversion. Only **13.45 mW input** remains for all other omissions at the selected read price. A 42 KiB/group RAM, address generation, clocking and prefetch must fit the residual budget. No manufactured player or advanced-node implementation has demonstrated these values.

## Reproduce

Run `sh run.sh` with Yosys c12172f, OpenROAD dcf3613, Icarus Verilog 13, Python 3.12 and NumPy 2. Set `READER_PDK` to an external cache and `OR_BIN` to OpenROAD if needed. The [pinned loader](../../../reader-prototype/digital/fetch_pdk.py) checks all three libraries and the technology and cell files. Builds stay in a temporary directory. Follow the [engine instructions](engine/README.md) for the separate receiving block. Run `python3 -B test_physical.py` to check timing failures, energy units and budget thresholds from the saved tables.
