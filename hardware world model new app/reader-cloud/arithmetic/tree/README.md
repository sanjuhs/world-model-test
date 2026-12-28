# Fusing four signed products into an accumulator

[Generate RTL](generate.py) · [Design comparisons](summary.csv) · [Gate activity](edges.csv) · [Power](power.csv) · [Slew sensitivity](slew.csv) · [Bridge timing](chain.csv) · [Nine-engine replay](../splice/README.md)

**Use the `wide` variant.** Fusing a signed column compressor with the accumulator lowered TT random energy above idle from 1.443 to **0.967 pJ/MAC** at 6 ns. This saves 33% of that term relative to [tap16](../../stream/clocked/README.md). At 8B × 150 tokens/s even the new incremental arithmetic term alone would cost 1.16 W before clocked idle, padding, speculative overhead, transfer, storage, local reduction, attention and conversion losses. This block-level estimate cannot establish a 1 W system.

| ICsprout55, TT | Cell area µm² | Random / correlated / quiet mW | Incremental pJ/MAC, random / correlated | Full-rate pJ/MAC, random / correlated |
|---|---:|---:|---:|---:|
| tap16 | 32,818 | 8.412 / 8.126 / 1.220 | 1.443 / 1.386 | 1.688 / 1.631 |
| wide | 26,952 | 5.886 / 5.653 / 1.067 | 0.967 / 0.920 | 1.181 / 1.134 |

## Exact arithmetic

Each of eight rows multiplies four signed 4-bit weights by four signed 8-bit inputs. The [generator](generate.py) complements partial products involving exactly one sign bit. For four products their positive offset is 4 × (128 × 7 + 8 × 127) = 7,648. Adding 8,736 brings the offset to 2¹⁴. A Dadda tree compresses the columns to heights 13, 9, 6, 4, 3 and 2 using 104 full and 12 half adders per row. The two final operands still contain the offset. Appending four one bits to one operand adds −2¹⁴ modulo 2¹⁸, cancelling it in the accumulator. The maximum positive 64-product sum is 65,536. It fits in 18 signed bits.

The first layouts register the tree at heights 2, 3 or 4 and use a separate 14-bit sum register. The fused layout removes that last bank of 112 registers. A metadata bubble clears the accumulator before the first accepted weight. Every valid beat adds both remaining vectors, and the last beat triggers a copy before the next block. The original output schedule, scale multiplication, commit and FIFO controls remain. [Operand enables](../../stream/clocked/stages.py) freeze inactive data banks. There are 1,526 registers versus 2,022 in tap16. The 88 clock gates cover 1,339 registers and have at most 16 sinks.

## Timing, including failures

The [standard screen](windows.csv) varies activation arrivals from 0.10 to 3.90 ns and slew from 25 to 300 ps. RX arrives at 0.10–1.50 ns with 50 ps slew. The clock has 50/20 ps setup/hold uncertainty. The three operating points are TT 1.20 V at 25 °C, SS 1.08 V at 125 °C and FF 1.32 V at −40 °C. The flags in [summary.csv](summary.csv) cover this screen and the 3.50 ns request budget. The stricter [combined screen](chain.csv) varies RX slew from 25 to 500 ps while maintaining the full activation window.

* All four initial variants missed the request deadline. The height-3 and height-4 layouts also missed setup. The first fused build missed hold by 2.91 ps. Moving the [request branch](tap.tcl) ahead of the internal delay chain left height 2 late by 13.94 ps. On fused it solved request timing but left a 3.46 ps hold violation.
* One [slow-corner hold buffer](repair25.tcl) made `final` pass the standard screen. This build still failed setup by 96.33 ps at 1.50 ns under the stricter RX slew constraint.
* [Resizing six cells](wide.tcl) produced `wide`. At 1.50 ns under the broader screen, worst setup and hold were +60.50 ps and +7.03 ps. The latest request arrived at 3.222 ns. At 1.75 ns the setup check failed by 189.5 ps. The [buffered bridge](../../reduction/handoff/README.md) reported a 1.348 ns latest output. Its assumed loads include the sinks. Among [131 engine inputs](loads.csv), replicated valid uses up to 71.29 of 100 fF, leaving about 28.71 fF for interconnect. [All 37 outputs toward the fold](arrival.csv) fit the isolated input limits with 5 fF assigned per driver.

## Power and verification

The matched 274-cycle, 1,644 ns replay issues 8,192 MACs per active window. Select `variant=wide`, `method=vcd_clock` in [power.csv](power.csv). Timing uses propagated clocks. Power uses the [reference VCD clock method](../../stream/clocked/README.md), which counts actual stopped branches. The default alternative overcharges gated clocks. All 26,228 pins have annotated activity. The 46 missing RC drivers are 45 clock-balancing outputs and the unused wire7 branch left by the request repair. With quiet traffic no gated register clocks rise. Random traffic gives 180,518 register clock rises versus 307,494 in tap16.

Pay the quiet cost continuously while clocked plus the increment for issued MACs, or use the full-rate cost at that utilization. The [TT input slew rerun](slew.csv) holds the VCD and routing fixed. Moving RX and activation transitions from 50/50 to 500/300 ps changes random power from 5.88558 to 5.88824 mW. These are Liberty estimates with global-route RC and zero-delay functional switching. A six-level combinational compressor could glitch substantially. Detailed inter-block routes, skew, load changes, delay-aware activity and hardware measurements are outstanding.

[Each generated design](basis.csv) passed 16,384 single-lane signed pairs, four extremes and 8,192 four-product random cases. [Ten transaction tests](replays.csv) per RTL and gate build cover stalls, signed extremes, scale errors, abort and silent payload corruption. The latter checks the numerical effect of an undetected error. Two intermediate output-branch layouts were screened for timing only. The [integrated gate check](../splice/README.md) replaces all nine engines in a complete group.

## Reproduce

Run `sh verify.sh` for RTL and numerical tests. Use Python 3.12.13, Icarus 13.0, Yosys c12172f, OpenROAD dcf36133 and the [same external ICsprout55 library](../../../reader-prototype/digital/README.md). Set absolute `PDK` and `OR_BIN` and run `sh run.sh` for all layouts. Optionally set `TAP16` to an existing tap16 directory ending in `deep16/repaired/fix/output`. The script prints a scratch root. Re-extract with `python3 -B extract.py "$ROOT"` and `python3 -B extract_slew.py "$ROOT"`. To build only the fused layouts invoke `sh /path/to/tree/build.sh fused` in an empty scratch directory. The two usable netlists are in `repaired/fix/close/final` and its `wide` child.

## Activation slew follow-up

The three-position [issued controller](../../activation/storage/issued/timing.csv) reaches 355.746 ps at its slow corner. The earlier 300 ps activation screen alone was insufficient. The [expanded test](boundary.csv) applies 300, 360, 400 and 500 ps ceilings while retaining 3.9 ns latest activation, 25–500 ps receiver slew, and the same input phase sweep. At a 1.50 ns latest bridge arrival the slow-corner setup margin remains +60.50 ps at each ceiling. A 1.75 ns arrival still fails by 189.5 ps. The extra screen changes timing evidence only. No additional switching estimate is inferred.

Run `python3 -B boundary.py` for the saved comparison. Pass the full path to the external wide engine directory as the first argument for a fresh OpenROAD run with the same PDK environment.
