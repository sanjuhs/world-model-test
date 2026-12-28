# Matching activity on the predictive 7 nm netlists

[Input digests](netlists.csv) · [113 functional checks](checks.csv) · [36 activity windows](edges.csv) · [Missing VCD events](pulses.csv) · [Controlled reruns](variations.csv)

**All 113 functional replays passed. Two raw activity windows lost four zero-duration clock pulses each.** Both are random packer runs, one after routing and one after the additional local repair. The same sixteen flops still saw the four rising events in the simulator. The original activity files retain the discrepancy. The delay experiments below are diagnostics only.

## Matched clock windows

The experiments use the mapped netlists for all four blocks, the global-route netlists for the same blocks and three local repairs for fold, packer and bridge. The local comparison keeps the existing routed stream. Each [replay](run.sh) compiles the supplied standard-cell Verilog with Icarus 13.0. Icarus does not drive the delayed input nets normally supplied by timing checks. [The scratch-only view](views.py) strips specify blocks and directly aliases those delayed inputs to their pins. It retains the original cell logic, UDP tables, clock gates and signal polarities. No physical delays are back-annotated.

| Block | Clock and VCD scope | Active window | Active gated FF rising events | Quiet gated events |
|---|---|---|---:|---:|
| [Fused stream](../../arithmetic/tree/README.md) | 6 ns, `tb/dut` | 274 clocks, 8,192 MACs | 129,280 | 0 |
| [Full fold](../../reduction/fold/README.md) | 6 ns, `tb/dut` | 274 clocks, 128 inputs, 16 outputs | 62,656 | 0 |
| [Packer](../../reduction/packer/README.md) | 6 ns, `tb/dut` | 784 clocks, 288 outputs | 34,560 expected | 0 |
| [Bridge](../../reduction/handoff/README.md) | 2 ns and 6 ns, `pace/dut` | 2,352 fast clocks, 1,632 payloads | 626,688 | 0 |

The bridge also ran at 138 slots with 1,656 fast clocks per window and the same payload count. Its 196-slot files are named `random.vcd`, `quantized.vcd` and `quiet.vcd`. The 138-slot filenames include `_138`. The quiet trace follows one random priming epoch, so the quiet functional log still reports the 1,632 earlier words. Active cases verify three epochs, with only the middle one recorded. Stream and fold use the same three primary names. Packer pricing uses only random and quiet. The VCD unit is one picosecond throughout.

The [edge counter](count.py) traces the routed clock buffers back to primary clocks or clock gates, checks every observed flip-flop clock against its source and hashes the ordered instance, source and rising timestamps. The 55 nm reference agrees on stream, fold and active bridge clock counts. The new packer has 293 gates including the root versus 310 on the earlier implementation, so the comparison uses checked outputs and the expected number of register updates.

## Why the packer count differs

The packer stores four vectors of 72 × 60 bits and clocks a 60-bit output register 288 times. This gives 34,560 gated register rises. In both routed versions one 16-sink leaf, `_11379_leaf2`, is missing four rises in the VCD. The count falls to 34,496, or 0.185% fewer gated register events. That fraction is **not a power correction**. Clock-tree, combinational and other energy do not scale identically.

An independent [event monitor](probe.py) sees both a rise and a fall at each of 1,245,000, 2,427,000, 3,591,000 and 4,773,000 ps. All sixteen sinks trigger at each timestamp. Timestamp sequences from all 293 monitored gates agree with the mapped run. The VCD records the final low level of the pulse. [Additional replays](variations.py) isolate the cause.

| Perturbation on both routed layouts | Mismatched clock sequences | Raw gated FF rises |
|---|---:|---:|
| Original zero-delay run | 1 | 34,496 |
| Shift inputs from 2,600 to 1,600 ps before rising edge | 1 | 34,496 |
| Give flop output buffers 1 ps delay | 0 | 34,560 |
| Give ICG enable inputs 1 ps delay | 0 | 34,560 |
| Shift inputs and give flop outputs 1 ps delay | 0 | 34,560 |

Every case retained 288 verified words, 9,365 output flips and 40 root gate rises. This points to internal zero-delay ordering between the nested memory clock and changing enables. It does not establish a physical pulse width or physical timing safety. The 1 ps values deliberately separate simulation events and provide no process characterization.

## Rebuild

Run `python3 -B test_replay.py` for the saved comparisons. For the complete run, export absolute `ASAP` and `ROUTES` paths to the [library and mapped inputs](../setup.py) and [routed scratch](../physical/layout.sh). The script expects `$ASAP/net/<top>/mapped.v`, `$ROUTES/<top>/gates.v` and the local alternatives at `$ROUTES/<top>/local/gates.v`. Run `sh all.sh` to build external scratch windows, compare archived digests and rerun the diagnostic probes. Use `python3 -B collect.py "$SCRATCH"` to repeat extraction. The optional `--save` flag updates the CSVs after a deliberate input change.

For one layout, run `TOP=fold NETLIST="$ROUTES/fold/gates.v" sh /path/to/replay/run.sh` with `ASAP` exported, from an empty external scratch directory. A fresh directory keeps cell views and waveform files outside the source tree. This is functional and switching evidence for a predictive library. The separate physical and power runs are needed for frequency and energy estimates.
