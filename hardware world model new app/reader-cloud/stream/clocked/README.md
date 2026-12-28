# Gating the 6 ns scaled dot-product engine

[Stream design](../README.md) · [Power and timing](power.csv) · [Clock edges](edges.csv) · [Activation interface](windows.csv) · [Functional replays](replays.csv) · [Failed repairs](setup_only.csv)

**A separate request driver and clock gates on 1,835 of 2,022 registers reduced one engine's projected typical power from 10.43 to 8.41 mW under random traffic and from 5.72 to 1.22 mW with no traffic.** The final design, `tap16`, passes the isolated 6 ns timing checks with just 5.68 ps of hold margin at the fast corner. These are ICsprout55 library and global-route estimates for one engine.

## Energy per operation

All designs use the same [input vectors and exact numerical oracle](../vectors.py). Two steady-state frames offer 8,192 signed W4 × INT8 MACs over 274 cycles at 166.67 MHz, or 4.983 GMAC/s. This includes multiplication by the FP16 scale significand and the scaled output interface. The final column is the latest request arrival at the 5 fF output pin with a 3.50 ns budget at the controller input. Routing between those two pins needs additional time.

| Design | Area µm² | TT random / correlated / quiet mW | Worst setup / hold ps | SS request ns |
|---|---:|---:|---:|---:|
| Original pipeline | 34,673 | 10.428 / 10.176 / 5.723 | 559 / 11.14 | 3.249 |
| Six enabled banks, ≤8 sinks | 32,914 | 9.084 / 8.812 / 4.124 | 640 / 11.37 | 3.592 |
| Six enabled banks, ≤16 sinks | 33,033 | 9.042 / 8.767 / 3.992 | 231 / 0.34 | 3.675 |
| Extended gating, ≤8 sinks | 33,461 | 8.897 / 8.624 / 1.675 | 522 / 7.52 | 3.859 |
| Extended gating, ≤16 sinks | 32,813 | 8.412 / 8.126 / 1.220 | 491 / 5.68 | 3.930 |
| Extended gating and dedicated request driver, ≤16 sinks | 32,818 | 8.412 / 8.126 / 1.220 | 491 / 5.68 | 2.921 |

The full-rate random cost of `tap16` is **1.688 pJ/MAC**. At partial load, linear interpolation between idle and active costs means paying 1.220 mW per clocked engine plus 1.443 pJ per issued MAC. Do not add full-rate pJ/MAC to the idle floor. Correlated weights give 1.631 pJ/MAC full rate and 1.386 pJ/MAC above idle. Neither amount covers memory, clock generation outside the engine, final reduction, cache, drafting or attention.

For example, three target positions per pass and 2.5725 outputs per pass would require 933 GMAC/s at 100 tokens/s for dense 8B before padding. At the random incremental cost that alone takes **1.35 W at the rails**, even before charging clocked idle. The corresponding figure at 150 tokens/s is 2.02 W. The gating change saves energy compared with this 55 nm engine but leaves the advanced-player arithmetic target unverified.

## Why the clock method matters

[The synthesis step](synth.sh) follows the original pipelined and gated variants. [Data enables](stages.py) freeze unused multiplier operands, products, sums and scale stages while keeping transaction and fault controls live. [Gate splitting](split.py) limits clock fanout per gate. The final design uses 119 integrated clock gates. No reset or cycle is inserted in the datapath.

The default propagated-clock power run estimates 10.725 mW random and 5.943 mW quiet for `tap16`. [The replay](check.sh) first performs all timing checks with propagated clocks. For the second power estimate only, it then removes the propagated clock and references a 6 ns virtual clock, allowing actual gate-output activity from the VCD to determine switching. Both methods exactly reproduce the ungated control at the saved precision. The table uses `method=vcd_clock`. The two reported methods are alternative estimates, not additive terms.

[Independent counting](edges.py) finds 307,494 register rising edges during random traffic and 51,238 during quiet, compared with 554,028 for the ungated case. The extra 256,256 edges match the expected updates for 16 metadata, 256 weight and 128 result beats. All 39,072 reported pins received activity annotations. The 52 missing RC drivers are clock-tree balancing outputs. Functional zero-delay VCD omits glitches and physical skew. The power estimate is sensitive to pin slew, internal library models and the clock treatment.

## Timing and failures

- TT is 1.20 V at 25 °C, SS 1.08 V at 125 °C, FF 1.32 V at −40 °C. Placement, clock-tree synthesis and global routing use the [same original flow](../route.tcl), with a 2 ns initial optimization and [5 ns slow repair](../repair.tcl). The operating check uses 6 ns, 50/20 ps clock uncertainty for setup/hold and 0.10–1.50 ns RX arrival.
- All four gated layouts initially failed FF hold, by 5.71–12.40 ps. [A fast-corner repair](hold.tcl) added 16 buffers to `deep16`. All four then passed the isolated checks. None met the 3.50 ns [request input budget](../../activation/storage/controller/group.sdc) at SS. [Optimizing the output for setup alone](take.tcl) shortened every path but broke hold by 54–351 ps.
- [A separate driver](tap.tcl) takes the same signal before the internal delay chain. It preserves internal hold and brings the SS request down to 2.921 ns at 108 ps slew. An earlier script assumed an exact new net name, leaving a disconnected pin and failing functional replay at cycle 28. The corrected flow resolves the allocated name and [checks both branches](topology.py) before accepting a netlist.
- [The interface sweep](screen.tcl) varies activation input slews from 25 to 300 ps with arrivals from 0.10 to 3.90 ns. Across all three corners the new design retains at least 1.480 ns activation setup, 93.82 ps activation hold, 2.472 ns gate-enable setup and 48.17 ps gate-enable hold. The 5.68 ps overall hold minimum is elsewhere. Full controller-to-engine routing, detailed parasitics and silicon remain untested.
- Ten tests per build cover signed extremes, random and correlated traffic, quiet, stalls, abort, malformed scales and an undetected payload flip. The last case deliberately reproduces the fault in the unprotected input word. Passing its oracle does not imply error detection.

## Rebuild

Run `python3 -B test_clocked.py` for the saved checks. Run `sh run.sh` here to regenerate all five CSVs, with `PDK` pointing at the [pinned external ICsprout55 cache](../../../reader-prototype/digital/README.md) and `OR_BIN` pointing at OpenROAD. The script prints its fresh scratch directory and retains its logs, databases, netlists and VCDs there. Use `python3 -B results.py "$SCRATCH"` to re-extract the tables. This run used Python 3.12.13, Yosys 0.68+post c12172f, Icarus 13.0 and OpenROAD dcf36133. The output branch depends on deterministic instance naming and will stop on a topology mismatch.
