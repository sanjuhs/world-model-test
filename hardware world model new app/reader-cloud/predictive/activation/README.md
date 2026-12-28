# Predictive 7 nm three-position activation controller

[Gate activity](activity.csv) · [TT power](power.csv) · [Corner screens](timing.csv) · [Repairs](repairs.csv) · [Ports](ports.csv) · [Inputs](inputs.csv) · [Short wires](links.csv)

**One controller consumes an estimated 36.23 µW while clocked idle and 265.70 µW during the rotating random read trace.** The increase is 1.965 pJ per 128-bit read at 6 ns per controller cycle. This is the [one-bank design](../../activation/storage/compact/compact.v) that supplies three verification positions to nine engines. It covers the sequencer, repacking, short history, selection, local clocks and loaded outputs. It excludes the SRAM, its clock pin, Q launch drivers, writes, cross-voltage interfaces, engines and inference.

## What to charge

Use `profile=local`, `method=vcd_clock` in [power.csv](power.csv). The TT predictive supply is 0.70 V at 25 °C. Every X output carries 8 fF, each address and enable 20 fF, the local fault flag 3 fF and remaining controls 8 fF. The prior [55 nm early controller](../../activation/storage/issued/power.csv) uses 1.2 V at 25 °C and 8 fF on the fault output. Fault never switches during these power windows. Its 8 fF control run on the predictive design gives the same TT power but fails the slow-corner output screen.

| Controller | Clocked idle mW | Repeated mW | Rotating mW | Zero data mW | Rotating incremental pJ/source bit |
|---|---:|---:|---:|---:|---:|
| Original 55 nm | 0.24698 | 2.30079 | 2.30375 | 0.98958 | 0.137587 |
| ASAP7 RVT | 0.03623 | 0.26553 | 0.26570 | 0.14254 | 0.015351 |

For each continuously clocked controller, add idle mW once and multiply the incremental pJ/bit by the useful activation rate in Gb/s. Alternatively, charge total mW during the matching trace. The measured trace carries 49,152 source bits in 3,288 ns. The three consumers reuse those bits. Do not multiply the energy by three or add the X loads twice. At 48 controllers continuously replaying this trace, 12.75 mW would cover these controllers alone. This does not establish a system power or throughput figure.

**The SRAM remains a separate 55 nm reference.** The [256 × 128 table](../../activation/storage/views.md) gives 12.0293 pJ/read and 16.2931 pJ/write at 1.2 V, 25 °C. The longest default clock-to-Q entry across its corners is 3.3032 ns, leaving only 46.8 ps to the local 3.35 ns input assumption at that table maximum. No 7 nm SRAM was synthesized. A 1.2 V SRAM cannot be assumed to directly drive 0.7 V logic, or share a die across these processes. Real level conversion, package connections, skew, rail power and the memory's external load depend on implementation. The 20 fF address loads here represent local sinks. The controller's mean TT Q input load is 1.615 fF before external wires. Do not treat it as the entire [prior Q route](../../activation/storage/compact/load/README.md) or scale the 55 nm macro numbers by voltage.

## Timing boundaries

The 40 µm square [layout](layout.sh) contains 344 µm² of cells after placement, clock trees, global routing and repair. Initial TT hold was −214.94 ps. FF hold was −230.88 ps before the final repair. Timing uses TT, SS (0.63 V, 100 °C) and FF (0.77 V, 0 °C) with 50/20 ps setup/hold uncertainty. Memory control hold windows carry forward the [issued study](../../activation/storage/issued/screen.sh) as external requirements. They are independent assumptions on the predictive logic. No joint SRAM closure was attempted.

| Profile | Outcome |
|---|---|
| local | All three corners pass. Worst setup +1,951.18 ps and hold +13.87 ps. Maximum output transition 284.05 ps. |
| localguard | All pass at 3,600 ps late Q, 300 ps Q transition and 4,100 ps late take. Setup at least +1,351.18 ps. |
| base | Same loads as local except 8 fF fault. SS fault transition 418.01 ps exceeds the 320 ps screen although the built-in violation report is clear. |
| forward, late, route, raw | 370 or 500 ps Q transitions exceed the library limit at every corner. |
| medium, long | X at 15 fF fails SS. At 30 fF all corners report violations. |
| fasttake, linked | At 10 ps minimum take slew and 100 ps early arrival SS hold fails by 9.57 ps. A 200 ps early arrival passes. |

[Profile definitions](profile.tcl) and [constraints](block.sdc) keep the failures visible. The extra screen checks all outputs at 320 ps and X at the stream engine's tighter 300 ps limit. The [connection sensitivity](links.py) spends the lumped X and take loads on one receiving pin plus an M4 or M7 line. For the linked case this allows roughly 31–34 µm per X line, with about 15.88 ps minimum modeled slew margin. The [10 fF engine take output](../physical/ports.csv) is later than 318 ps at the earliest corner, supporting the conditional 200 ps assumption. This is a one-sink estimate. It does not validate synchronized takes from all replicas, placement of all nine engines, fault fanout or distributed wire coupling.

## Checks and reproduction

The [original testbench](../../activation/storage/issued/replay.sv) uses a synchronous functional memory equivalent. Each active case checks 1,920 reads, addresses, completion and 7,680 accepted 96-bit words. An empty descriptor exercises idle. Eight- and fourteen-billion labels are paired controls using identical short compact traces. They do not encode trained activations. Gate replay tracks every edge on 530 flip-flops including 480 behind 30 clock gates. The steady window has 98,304 gated sink rises in active cases and zero at idle. All 8,284 activity pins are covered. A 7 fF X increment predicts the observed TT switching delta within 1 nW. The power report uses zero-delay functional VCD. Only unused clock balancing pins lack parasitics. Conditional Liberty arc warnings are retained in scratch. Detailed routing, delays in the gate simulation, glitches, variation and silicon calibration remain outstanding.

Run `python3 -B test_activation.py` for archived checks. To regenerate, set `ASAP` to an absolute external cache directory without spaces and `OR_BIN` to OpenROAD. Run `sh run.sh` with Python 3.12, Yosys c12172f, OpenROAD dcf3613 and Icarus 13. The [pinned setup](../setup.py) verifies the external predictive views. Raw logs, netlists and VCDs remain in the printed temporary directory. Reprocess there with `python3 -B collect.py "$SCRATCH"` from this folder and `python3 -B links.py` with the same cache.
