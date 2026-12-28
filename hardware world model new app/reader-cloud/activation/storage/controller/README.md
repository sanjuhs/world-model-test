# What does a working activation controller cost?

[Player budget](../../../README.md) · [Memory](../README.md) · [324 system cases](budget.csv) · [Timing](corner.csv) · [Power](activity.csv) · [Clock edges](edges.csv) · [Pin constraints](limits/README.md)

**The dense 8B candidate at 48 groups projects 108.33 tokens/s and 0.985 W input.** The estimate includes an implemented 55 nm activation controller and tabulated 55 nm SRAM events. It depends on much more aggressive targets for storage, the removable link and the inference player. Substituting the simulated 55 nm reader and a small ROM energy reference raises the same scenario to **1.342–1.381 W**. There is no end-to-end hardware measurement.

## Single-sequence results

| Dense W4 | Groups × 32 data pins | Aggregate tokens/s | 5th percentile | Input at design goals | Replies ≥100 tokens/s and <1 W | Input with 55 nm reader and small ROM reference |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 48 | 108.33 | 100.83 | 0.985 W | 3,956 / 4,096 | 1.342–1.381 W |
| 8B | 52 | 116.07 | 108.04 | 1.049 W | 0 | 1.434–1.476 W |
| 8B | 64 | 138.86 | 129.32 | 1.234 W | 0 | 1.700–1.751 W |
| 8B | 70 | 149.41 | 139.17 | 1.324 W | 0 | 1.831–1.885 W |
| 8B | 72 | 153.25 | 142.77 | 1.353 W | 0 | 1.872–1.928 W |
| 14B | 96 | 115.54 | 107.55 | 1.734 W | 0 | 2.435–2.509 W |

The [replay](budget.py) uses 4,096 synthetic replies of 512 outputs each, starting at 2,048 tokens. It prices a 100M draft with serial state catch-up, bursty 85% conditional acceptance, three target positions per pass, 70% arithmetic utilization, padded stripes, one shared cache traversal, 90% conversion and no added idle time. The rate is total outputs divided by total time. No trained model established that acceptance rate. At 48 groups, 140 replies fall below 100 tokens/s. No tested configuration reaches 150 tokens/s below 1 W.

All table rows use the packed split16 controller, 20 fF Q sensitivity and 25 °C typical SRAM. The [design goals](../../../restart.md) assume 0.070 pJ/stored bit, 0.080 pJ/raw bit, 1 mW/group plus 0.6 mW for extra issue banks, and 0.20 pJ/target W4 MAC. Neither a 28 nm disc nor a 7 or 12 nm player was simulated. The final column substitutes the small 55 nm ROM event and [earlier 55 nm front end](../../../gate.py) from correlated to random weights while retaining optimistic computation. It parks the front end only during eligible gaps, adds 8 ns per restart and leaves clocks on during the additional SRAM fill. Throughput changes by less than 0.01 tokens/s. The [55 nm non-speculative comparison](../../../README.md) uses different arithmetic and scheduling.

**Power accounting.** At 48 groups, 864.29 mW of projected input covers the prior workload and additional fill time, 42.52 mW covers local memory events and leakage, 3.27 mW covers the modeled memory pins, and 75.03 mW covers the complete read controller. These replace the old standalone selector and assumed packing charges. All four numbers include conversion once. The 14.88 mW remaining at the input is just 0.317 mJ per verification at the rails. An increase of 0.0092 pJ/stored bit alone exhausts it. Changing only the local SRAM table to typical 85 °C gives 0.995 W, and fast 125 °C gives 1.296 W. These are sensitivities, not co-characterized corners.

At 72 groups the design needs to save 5.32 mJ per verification to reach 1 W, more than the 4.83 mJ for all dense W4 multiplies at the assumed price. A change to arithmetic alone cannot bridge this gap. [Lower KV precision](../../../cache-study/precision/README.md) can help, with separate accuracy and conversion costs. Its savings are excluded here.

## What was built

The [feeder](feeder.v) selects the last requested synchronous SRAM output. The [circular queue](ring.v) stores three 128-bit words and delivers four 96-bit vectors without shifting 384 storage bits after each consumption. Its next request accounts for a pending response. The [joined design](group.v) incorporates the three-engine [selector](../../share.v) so its internal handshakes and power are counted together. [Unpacked](unpacked.v) uses 14 banks instead of 11 and ignores 32 bits per 128-bit row. Each block was synthesized with Yosys and placed, clocked and globally routed with OpenROAD. The table uses typical 1.20 V, 25 °C power and worst margins across nine screens.

| Implementation | Active / quiet mW | Incremental pJ/source bit | Minimum setup / hold ps | Passing screens |
|---|---:|---:|---:|---:|
| Packed, no gates | 3.706 / 1.515 | 0.1466 | 37.0 / 2.8 | 9 / 9 |
| Packed, four large clock gates | 3.045 / 0.077 | 0.1985 | −561.0 / 11.1 | 0 / 9 |
| Packed, 8 registers per gate | 2.892 / 0.272 | 0.1753 | 79.3 / 10.2 | 9 / 9 |
| Packed, 16 registers per gate | 2.793 / 0.161 | 0.1761 | 163.7 / 4.4 | 9 / 9 |
| Unpacked, 8 registers per gate | 2.713 / 0.223 | 0.1665 | 135.2 / 1.6 | 9 / 9 |

The original stand-alone shifter and ring both missed the 1.1 ns output contract at slow process. Their worst setup margins were −41 and −744 ps. Combining the queue and selector removes that artificial boundary. Automatic gating initially left up to 128 registers on one gate, causing hundreds of slew violations. [Splitting the gates](split.py) and changing the optimization constraints resolved those violations for this isolated screen. The packed 16-register version occupies 16,145 µm² of cells in a 300 µm square and drives 288 activation outputs. The 8-register solution costs 5.64 mW more input across 48 groups but has more hold margin. With the unpacked 8-register controller the system projects 106.88 tokens/s at 0.989 W.

## Why the clock estimate changed

The initial [power report](power.csv) priced the packed split16 block at 3.681 mW active and 1.556 mW quiet. Switching power in the clock group stayed constant despite changing gate enables. The [edge counter](edges.py) independently found **98,304 rising edges** on the 480 gated register clocks out of 263,040 possible in the active window, and **zero** during quiet. The upstream clock ran for all 548 cycles in both cases.

[The second pass](joint.tcl) keeps the propagated clock through all timing reports. For power only, it replaces that clock with a 6 ns virtual reference and reads the gate-level waveforms for every pin, including gated clocks. All 15,688 split16 pins were annotated. The ungated control agrees between methods at every corner. The [activity-based result](activity.csv) lowers the 48-group estimate from 1.047 to 0.985 W. Both reports are retained. Power still relies on zero-delay activity, library models and estimated routing. Validate clock and glitch energy with delay-annotated simulations before treating 15 mW as usable headroom.

For a 3,288 ns steady-state window, incremental pJ/bit equals active minus idle mW times 3,288 divided by 49,152 source bits. The budget charges this increment for all grouped reads, plus quiet power for the whole response. Random and quantized **weight** tests share activation vectors and request timing, so equal controller powers are expected. The memory launch sensitivity counts upward Q transitions times an assumed 0, 20 or 50 fF external load and 1.2 V squared. It also charges the SRAM input clock pins continuously. Unused high Q bits in the unpacked option are assumed constant. The pin term excludes the external clock tree, addresses and write drivers.

## Timing and functional evidence

- The [original constraints](timing.csv) use a fixed 420 ps CEB hold, which is too tight at typical and fast process and too short at the slow corner. The [revised sweep](corner.sh) rounds the [memory read limits](limits/enable.csv) up to 246, 187 and 452 ps respectively. All reserve 1 ns of setup plus 50 ps setup and 20 ps hold uncertainty. Conditions are typical 1.2 V at 25 °C, slow 1.08 V at 125 °C and fast 1.32 V at −40 °C.
- Q arrival is 0.10–3.35 ns, request arrival is 0.10–3.50 ns and the bank index is assumed available within 0.50 ns. The three cases use CEB load / Q slew / latest activation of 20 fF / 80 ps / 3.0 ns, 9 fF / 14 ps / 3.0 ns, and 15 fF / 80 ps / 3.9 ns. The output load is 8 fF. The [isolated engine](limits/README.md) passes the wider input sweep with only 1.24 ps minimum hold. Clock skew between blocks remains open. Missing RC annotations on the joined designs were confined to clock load cell outputs.
- Every joined gate netlist replaced the controller in the [nine-engine replay](joined.sh). Twelve weight and phase cases matched all 27,648 scaled results per variant. The meter permits wrapping at the end of its 512 vectors to maintain steady state after three prefetched requests. Quiet records no requests after initial prefetch. The [finite-session test](test_group.py) separately checks 53,764 consumed 96-bit vectors per layout with bounded offers, random pauses, back-to-back sessions, interrupted reads and forced failures. Early demand or more than one word of engine skew invalidates the transaction. Reset before resuming after a fault.

**Open work.** The SRAMs and arithmetic engines have separate timing views. The group layout excludes physical macro placement, bank address generation, write steering, full multicast routing, a common clock tree and output accumulation beyond the priced workload. The external address sequence and SRAM Q values were supplied by [a synchronous testbench](attach.svh). The 55 nm power estimator uses global-route parasitics. Neither the full chip nor the storage interface has passed signoff.

## Reproduce

Run `sh verify.sh` here for finite-session tests, standalone RTL, checks on failed and successful timings, and all system rows. Run `sh run.sh` to rebuild all eight layouts with Icarus 13, Yosys 0.68, OpenROAD dcf36133, Python 3.12 and NumPy 2.2.6. Set `OR_BIN` if OpenROAD is outside PATH and `READER_PDK` for an external cache. The [pinned loader](../../../../reader-prototype/digital/fetch_pdk.py) verifies all public cell files. The [memory and receiving engine checks](limits/README.md) use separate external inputs. All scratch layouts and waveforms stay outside the repository.
