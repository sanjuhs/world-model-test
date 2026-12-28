# Exact local sums before the reduction network

[RTL](fold.v) · [Testbench](tb.sv) · [Independent oracle](cases.py) · [84 replays](replays.csv) · [Power](power.csv) · [Timing](timing.csv) · [Clock edges](edges.csv)

**Combining eight scaled subtotals costs another 0.251 pJ per original MAC above idle in the 55 nm random replay.** One reducer per engine adds 0.249 mW while clocked and quiet. This covers local arithmetic and a registered 65-bit output. The [ring](../network.py), queue storage, long wires and final rounding require separate budgets.

## One scalar per clock during the burst

One [engine](../../stream/stream.v) emits eight blocks of eight signed 29-bit subtotals with five-bit exponents. Shift each integer left by exponent minus one to obtain units of 2⁻²⁴. The maximum after eight blocks is 8 × 65,536 × 65,504 × 2²⁴. It fits in 60 signed bits and exceeds the positive range of 59 bits. Each of eight rows gets its own accumulator. When the local frame commits, [sign extension to 65 bits](../precision/README.md) preserves the exact integer representation for the network.

The datapath captures inputs, aligns exponents, then adds in three 20-bit stages. It writes a row five cycles after accepting its subtotal, ahead of the next visit eight accepted scalars later. Results leave in row order on cycles 6 through 13 after the last committed input. A simultaneous read and overwrite of a row returns its prior value. Three consecutive 64-cycle frames without a gap passed the directed test.

For random and correlated traffic, the first 137-cycle TX frame starts on cycle 0. The reducer samples the MAC commit at cycle 155 and produces eight values on cycles 161–168, then repeats every 137 cycles. **A registered consumer can take the last row on cycle 169.** The extreme-value and two-stall cases delay it to cycle 171. A complete local vector is therefore unavailable at a release offset of 156 in this test. The test uses a single-rate TX and RX driving one engine. The actual three-way bridge, optional trailer, phase alignment and any additional queueing need separate offsets.

Faults remain latched until reset. An upstream fault, a wrong commit position, an invalid exponent or an out-of-envelope signed value suppresses the damaged frame. Prior accepted commits still finish draining. A silent payload bit flip upstream still propagates a changed answer. The boundary has no backpressure, timeout, checksum or rollback storage.

## Power and timing

[The 6 ns runs](run.sh) use the same external ICsprout55 library and [clock methodology](../../stream/clocked/README.md) as the engine. Each active 274-cycle window spans 128 input subtotals, 16 local results and 8,192 underlying MACs. The primary rows use the wider input timing window and measured VCD edge activity at all clock pins. Power is estimated at the rails.

| Implementation | Area µm² | TT random / correlated / quiet mW | Worst setup / hold ps | Constraint failures |
|---|---:|---:|---:|---|
| Ungated | 12,996 | 3.484 / 3.534 / 2.756 | 63.5 / 71.9 | One slow-corner capacitance violation |
| ≤8 sinks per clock gate | 10,696 | 1.757 / 1.812 / 0.485 | 89.2 / 11.0 | None in screen |
| ≤16 sinks per clock gate | 10,203 | 1.497 / 1.553 / 0.249 | 39.2 / 10.5 | None in screen |

In [power.csv](power.csv) select `variant=split16`, `profile=window`, `method=vcd_clock`. At TT the incremental random / correlated energy is 16.035 / 16.759 pJ per valid subtotal. Divide by 64 for the per-MAC increment, or multiply by eight for the incremental cost per local result. For a partial load, pay the quiet draw plus the incremental energy times valid input rate. Continuous random traffic including idle costs 19.227 pJ per subtotal. Only use one accounting method.

The 65 clock gates control 962 of 980 registers. Independent [VCD counting](edges.py) found 67,588 flip-flop rising edges under load and 4,932 while quiet. The original propagated-clock power calculation estimates 3.581 / 2.945 mW for random / quiet, overcharging the stopped branches relative to observed activity. For the second estimate, STA retains propagated clocks, then power uses a virtual 6 ns clock and VCD transitions. All 9,526 reported pins were annotated. Seven missing parasitic drivers are clock-balancing outputs. Both power methods agree on the ungated control.

The timing screen uses TT 1.20 V at 25 °C, SS 1.08 V at 125 °C and FF 1.32 V at −40 °C, 50/20 ps setup/hold uncertainty, 5 fF output loads and 2 ns of output delay budget. The isolated [tap16 output check](arrival.csv) shows a 2.322 ns latest commit at SS, beyond the original 2 ns assumption. The revised window allows 2.60 ns on commit, 2 ns elsewhere and 0.10 ns minimum. It uses input slew limits of 600 ps on fault, 250 ps on exponent and 450 ps on the other data and control signals. The slowest reducer output transition reaches 471 ps. Integration requires checking the receiving queue at that slew.

## Verification and reproduction

The software oracle decodes the received weights, reconstructs the signed activations and independently unpacks each binary16 scale. It sums in integer units. The tests check all 65 output bits, ordering, latency, commits and error handling. The RTL and three placed gate netlists each pass 19 scenarios. The gated 16-sink design passes eight additional simulations with the routed tap16 MAC netlist as its source. That paired replay agrees with the RTL-driven reducer power in this window. These are zero-delay logic simulations with estimated global-route RC. The isolated checks exclude joint placement, clock skew between blocks, post-route glitches, SRAM or buffer loads beyond the assumed output capacitance, and silicon characterization.

Run `sh verify.sh` for fresh RTL simulation and `python3 -B test_fold.py` to verify the numerical tables. For a full rebuild use Python 3.12, Icarus 13.0, Yosys c12172f, OpenROAD dcf36133 and the [pinned external PDK](../../../reader-prototype/digital/README.md). Set `PDK` to the extracted directory, `OR_BIN` to OpenROAD and `ENGINE` to the `deep16/repaired/fix/output` directory of a [rebuilt tap16](../../stream/clocked/run.sh). Run `sh run.sh` here. It prints the scratch path. Retained logs and VCDs can be reprocessed with `python3 -B results.py "$SCRATCH"`.
