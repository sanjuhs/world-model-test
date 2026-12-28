# Retiming the 500 MHz to 166.7 MHz handoff

[Previous implementation](../stream/README.md) · [Bridge RTL](bridge.v) · [Timing and power](bridge.csv) · [Slow-corner sensitivity](margin.csv)

**The revised handoff passes the three isolated timing screens with the original constraints.** Slow setup and hold margins are only 23 and 27 ps. A 30 ps increase in arrival uncertainty at both ends of the input window makes both checks fail. At the typical corner, the handoff consumes 8.92 mW on random traffic, up 1.39 mW from the previous base design.

## Why the revision works

The [first attempt](early.v) captures each 128-bit input and registers its one-hot destination before driving a bank of holding registers. It checks the physical start flag and errors on the fast edge, distributes reset through local flops and registers the slow start signals. The digital receiver and bridge reset together before a comma. The clocks are related. Each 6 ns clock rises 1 ns after a 2 ns clock edge. Both clocks run during reset.

In the first attempt the incoming toggle still drives a slow counter in the same cycle. The [final version](bridge.v) advances the logical frame counter using the previous registered valid bit and predicts start from that count. Start is sampled only with valid. This preserves the extra one-fast-cycle capture latency while shortening the path across clock domains.

| Build | Slow setup, ps | Slow hold, ps |
|---|---:|---:|
| Earlier base bridge | −930.5 | −124.6 |
| Registered input | −868.3 | −51.3 |
| Registered input after slow repair | −341.1 | +31.0 |
| Retimed counter | −152.8 | −70.1 |
| Retimed counter after slow repair | +23.5 | +27.1 |

All four new builds reuse the [same constraints](../stream/bridge.sdc), including the 200–850 ps input window, 1.5 ns latest output arrival, 50 ps setup uncertainty and 20 ps hold uncertainty. No timing exceptions were added. The last build is `retimed` in the CSV. Its 8,265 µm² of cell area includes buffering and the local clock trees.

| Final bridge | Setup / hold, ps | Random mW | Correlated mW | Quiet mW |
|---|---:|---:|---:|---:|
| Typical, 1.20 V, 25 °C | +511 / +86 | 8.924 | 8.733 | 5.530 |
| Slow, 1.08 V, 125 °C | +23 / +27 | 6.727 | 6.580 | 4.120 |
| Fast, 1.32 V, −40 °C | +682 / +79 | 11.900 | 11.648 | 7.459 |

No final pin slew or capacitance violations were reported. [Slow-corner phase checks](margin.csv) pass at 950 ps, but 900 ps misses setup by 11.7 ps. At the original 1,000 ps phase, a wider 170–880 ps input window misses setup by 6.5 ps and hold by 2.9 ps. This leaves little tolerance for extra wiring and skew.

## What was verified

[The existing three-way testbench](../stream/three.sv) verified all three source offsets on random, correlated and mixed inputs, plus an abort. The ten checks passed at RTL and again with the routed bridge and three routed arithmetic engines behind RTL TX and RX. Replacing both endpoints with their routed gate netlists also passed the mixed case at offset zero and the abort. The mixed case takes 1,652 wire beats, including eight escapes, for 768 scaled outputs from 49,152 MACs. The all-gate replay is zero-delay functional simulation, with ideal wiring between digital endpoints. It excludes analog circuits and the optional integrity trailer.

Power estimates use 822 active fast cycles or 1,644 idle cycles. All 6,183 final pin activities came from gate VCD. Global routing supplied estimated RC, with 37 unconnected clock-balancing outputs unannotated. Count this bridge once per 32-wire group in place of the original bridge. Add three [6 ns engines](../stream/power.csv) separately. The system still needs a joint layout, extracted timing, synchronized reset release, clock generation, droop and jitter measurements.

## Reset and idle contract

**Keep `rx_valid` low on at least the first two fast rising edges after synchronous reset release.** The earliest safe first word in the sweep is the third edge. Reset the bridge and framed endpoints together with both clocks running. Tests held reset low for at least 12 fast cycles and released it before a fast edge. The normal TX and RX path provides three empty edges even with source data ready immediately. An independent source or restart that bypasses framing must enforce the delay itself.

The [reset testbench](reset_tb.sv) drives 816 uniquely numbered words in six physical frames with an extended gap after word 408, plus two escape gaps. Its [15-case sweep](reset.csv) varies the first-word delay and all three release alignments. Values below are numbers of words lost. Early arrivals can toggle `sent` twice before the slow side can observe its first change. The bridge does not flag that loss.

| First fast edge to next slow edge | 0 empty cycles | 1 empty cycle | 2, 3 or 4 empty cycles |
|---|---:|---:|---:|
| 1 ns | 0 | 0 | 0 |
| 3 ns | 2 | 0 | 0 |
| 5 ns | 4 | 2 | 0 |

Only consume `staged[k]` on `valid[k]`. Use `valid[k] && start[k]` for the frame event. The marker can remain high while invalid. The [stream consumer](../stream/stream.v) already qualifies its frame check with `rx_valid`. Successful runs saw 36–39 invalid lane samples with a high marker but accepted exactly six starts and all 816 words in order. Even the three failed early-start cases counted six starts, so the test checks every payload as well. Zero-delay gate simulations and RTL produced identical reset tables.

## Reproduce

For the ten RTL checks and offline table tests, run from this folder with Python 3.10+ and Icarus.

```sh
sh verify.sh
sh reset.sh
python3 -B -m unittest test_bridge -v
```

For implementation run `sh run.sh` with the [same toolchain and external PDK cache](../stream/README.md#reproduce). The script repeats both implementations, the slow repair, timing probes and activity replays. Set `STREAM_GATES` to the absolute path of the stream build's `pipeline/repaired/gates.v` for the three routed arithmetic engines. Set `FRAME_BUILD` to the [digital build](../digital/run.sh) directory holding both `tx/ss_opt.v` and `rx/ss_opt.v` for the additional all-gate replay. The default functional replay uses the routed bridge with RTL neighbors.

To repeat the gate-level reset check, run `sh reset.sh` with `BRIDGE_GATES` pointing to the bridge build's `bridge/ss_repair/gates.v`, `FRAME_BUILD` pointing to the endpoint build and `READER_PDK` set to the external cache. These fast tests check synchronous logic and word ordering. They do not measure analog reset skew or metastability.
