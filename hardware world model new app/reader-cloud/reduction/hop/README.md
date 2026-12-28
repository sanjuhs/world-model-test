# One on-chip reduction hop in 55 nm

[Adder RTL](hop.v) · [STA](timing.csv) · [Early arrivals](early.csv) · [Power](power.csv) · [Gate replay](activity.csv) · [Input loads](pins.csv) · [Wire reach](leads.csv)

A **65-bit prefix adder with five gated register banks** accepted and registered one scalar per 6 ns slot. At 200 fF per outgoing wire the typical estimate is **1.592 mW** for continuous random merges and **0.0292 mW** for clocked idle. Charging this node and the outgoing load costs **9.38 pJ per merge above idle**. The 65-bit design needs incoming data no earlier than 200 ps for the tested fast-transition case. The entire ring and its schedule are separate experiments.

## Service

An upstream scalar, a local scalar or both may arrive in each enabled slot. One input passes through. With two, equal 12-bit temporal tags enable the sum and unequal tags invalidate the output and assert mismatch. With neither, valid clears. A deasserted shared step freezes state, including a pending error. There is no asynchronous backpressure. Slots, scalar identity, routing, already aligned two’s complement operands and terminal consumption are the scheduler's responsibility. Arithmetic wraps modulo 2^W. This circuit does no scaling, saturation, overflow reporting, storage or inference by itself. It adds one registered cycle to a route, with peak throughput 166.67 million accepted scalars/s in one direction.

## Timing results

Yosys and OpenROAD mapped, placed, built clock trees and globally routed each candidate in a 130 µm square. Estimated RC and slow-corner repairs use the [stream flow](../../stream/route.tcl). Cell areas below exclude the whitespace and inter-node wires. The clock has 50/20 ps setup/hold uncertainty. Ring arrival in [the primary test](hop.sdc) spans 0.10–2.00 ns at 600 ps slew. Other inputs arrive in 0.10–0.60 ns at 50 ps slew. All outputs have a 2 ns late budget before uncertainty. TT is 1.20 V at 25 °C, SS 1.08 V at 125 °C and FF 1.32 V at −40 °C. Slew and capacitance violations also fail a point.

| Split gates, 200 fF | Cell µm² | TT setup / hold ns | SS setup / hold ns | FF setup / hold ns | TT merge mW |
|---|---:|---:|---:|---:|---:|
| 32 | 1,590 | 1.328 / 0.039 | 0.859 / 0.093 | 1.536 / 0.006 | 0.816 |
| 64 | 2,778 | 1.348 / 0.025 | 0.731 / 0.091 | 1.549 / **−0.000172** | 1.534 |
| 65 | 2,870 | 1.346 / 0.051 | 0.663 / 0.093 | 1.547 / 0.027 | 1.592 |

- First synthesis using plain addition missed SS setup by 0.378, 4.353 and 3.087 ns respectively. The parallel carry prefix fixed setup but left hold failures, dead logic and gate loading problems. The split build removed unused prefix nets after mapping, cloned the integrated gate every 16 registers and used a 90 ps SS hold repair target. All trials are retained.
- Reducing the minimum input transition to 50 ps [exposes a hold failure](early.csv) for 65 bits at 100 ps earliest arrival. SS misses by 63.6 ps and TT by 21.8 ps. At 200 ps all three pass, with at least 36.4 ps hold slack at 200 fF. This load gives source port arrivals of 243–1,051 ps across corners. Actual shared-clock skew still needs integrated layout.
- At 100, 200 and 400 fF, TT 65-bit merge costs 1.174, 1.592 and 2.427 mW respectively. **400 fF violates SS output slew and capacitance** on the BUFX16 core driver. Use that power only as sensitivity. Timing flags are for individual corners in the primary test.
- [Pin extraction](pins.tcl) covers all 78 downstream ring inputs. The largest estimated internal load is 52.78 fF. With 200 fF total the residual allows about 765 µm on MET4 or 1,120 µm on MET5. At 100 fF that drops to 245 or 359 µm. [The line model](leads.py) applies LEF sheet resistance and area plus edge capacitance, adding the uniform line first moment to the loaded port arrival. The 30–70% transition estimate combines the original slew and ln(7/3) times this moment in quadrature. The slowest 200 fF estimate reaches 1.183 ns with 434 ps slew. This is a length sensitivity, excluding bends, vias, coupling, actual pin placement, availability of tracks and buffering. The output load already budgets the line and sink. Do not charge either twice.

## Energy accounting

Count idle power for every powered node over the whole interval. Add the incremental energy for each accepted operation. At typical 65 bits and 200 fF, injection is 8.35 pJ and bypass 8.18 pJ. Random merges every fourth cycle cost 10.87 pJ per accepted slot above idle. Their 0.482 mW average includes valid transitions. Continuous random sign-extended 16-bit inputs cost 9.34 pJ per sum because the replicated signs also switch. The patterns are synthetic. No local register file, global clock source or regulator is included.

Each [meter run](meter.sv) checks stalls, mismatch, reset and wraparound before warming up and counting 512 cycles. Gate VCDs include every post-repair cell. There were 4,490 annotated pins and zero missing activities in the 65-bit split build. Its only missing RC driver was a dummy clock balancing output. The five integrated gates each receive 512, 128 or zero rising edges in full, quarter or quiet traffic. A virtual clock for [power](measure.tcl) keeps generated clock activity from overriding the replay. Zero-delay gate simulation omits timing glitches. No detailed extraction, full-chip clock tree, voltage drop or silicon measurement is available.

Incremental pJ equals (active mW − idle mW) × 3,072 ns / valid slots. As a cross-check, 16,783 data transitions and 1,023 tag transitions at 1.2 V predict 0.41733 mW extra switching for 100 fF additional load. The change in reported switching power is 0.41733 mW.

## Reproduce

Run `sh verify.sh` with Icarus 13 and Python 3.10+ for RTL and archived data checks. For the full physical flow use Yosys c12172f and OpenROAD dcf3613 with the [ICsprout55 cache](../../../reader-prototype/digital/README.md). Set `PDK` to the absolute cache path, including H7CR functional Verilog, LEFs and the three Liberty files. Set `OR_BIN` to the OpenROAD executable and run `sh run.sh`. The runner uses a fresh scratch tree, retains databases and logs there and regenerates six compact CSVs here. Physical results can depend on tool revisions.
