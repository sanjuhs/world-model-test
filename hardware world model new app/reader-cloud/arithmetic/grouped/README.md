# Sharing four activations across eight output rows

[RTL](grouped.v) · [Paired sums](fuse.py) · [Power](power.csv) · [Simultaneous input sweep](boundary.csv) · [Power at wider slews](loaded.csv) · [Paired fold traces](paired.csv)

The best passing design, **PAIRWIDE**, uses **1.217 pJ per issued MAC above 1.090 mW idle** on synthetic random inputs. Correlated inputs give 1.161 pJ/MAC. These are 55 nm TT library estimates for one clocked engine. At 8B dense weights and 100 tokens/s, 1.217 pJ × 800 GMAC/s already takes **0.974 W** before idle, weight delivery, attention, cache and all other costs. At 150 tokens/s the same term reaches **1.46 W**. More savings are needed to reach 1 W.

## What changed

Use the [tap16 engine](../../stream/clocked/README.md) framing, accumulation, exact scale processing and validity pipeline. Each valid word supplies four signed activation bytes, each shared by eight signed 4-bit weights. The local alternatives each produce the same 32 products.

- TABLE forms the signed multiples once per activation, including odd 3×, 5× and 7×, then selects one per row.
- BOOTH decomposes the two's complement nibble into low and high coefficients with weight = low + 4 high. Low is w0 − 2w1 and high is w1 + w2 − 2w3.
- RADIX uses w0 + 2w1 and w2 − 2w3. The positive low half shares a 3× multiple.
- PAIRBOOTH and PAIRRADIX also register two 13-bit sums of pairs per row instead of four 12-bit products, then pipeline the 14-bit total. This saves 272 flops with no extra cycle. PAIRWIDE repeats setup repair on PAIRRADIX under simultaneous late and slow inputs.

[Exhaustive tests](exact.sv) check all 4,096 input combinations on each of eight lanes per decomposition, including −128 × −8 = +1,024. The [110 gate tests](replays.csv) match tap16 replay lengths, including fault and stall tests. Eight more [integrated tests](paired.csv) feed PAIRWIDE to the [100 fF output fold](../../reduction/join/README.md), matching the numerical oracle. These are functional zero-delay simulations. Two full frames sustain 8,192 issued MACs in 274 × 6 ns, or 4.983 GMAC/s. No extra publication delay was added.

## Comparable layouts

The first screen uses the same 50 ps input slew, activation delays 0.10–0.35 ns, receiver delays 0.10–1.50 ns, output loads 5 fF, setup/hold uncertainty 50/20 ps and at most 16 flop sinks per leaf gate. The energy column is (random mW − quiet mW) × 1,644 ns / 8,192. Do not add idle twice.

| Design | Area µm² | TT random / quiet mW | Incremental pJ/MAC | Limiting check |
|---|---:|---:|---:|---|
| tap16 | 32,818 | 8.412 / 1.220 | 1.443 | Reference |
| TABLE | 31,833 | 8.745 / 1.155 | 1.523 | SS hold −116 ps after repair, five pin violations |
| BOOTH | 30,536 | 8.321 / 1.203 | 1.429 | SS setup −67 ps |
| RADIX | 29,480 | 8.097 / 1.217 | 1.381 | SS request at 3.479 ns before wiring |
| PAIRBOOTH | 29,248 | 7.294 / 1.078 | 1.247 | At 25 ps activation slew, SS hold −3.9 ps |
| PAIRRADIX | 28,109 | 7.152 / 1.090 | 1.216 | Combined late inputs miss SS setup by 13.6 ps |
| PAIRWIDE | 28,110 | 7.152 / 1.090 | 1.216 | Combined test passes with little hold margin |

At nominal slew the incremental reduction from tap16 is 15.7% random and 16.3% correlated. [Flop edge counts](edges.csv) fall from 307,494 with the separate product stage to 237,862 with pairing over the active interval. Both see 51,238 in quiet. [Initial layouts](power.csv) have an _initial suffix, before request isolation and further setup repairs. The [intermediate repair](repairs.csv) uses an aggressive 3.15 ns request bound, distinct from the 3.50 ns system screen.

## Input timing and power

The [activation sweep](windows.csv) tests transition from 25 through 300 ps with delays 0.10–3.90 ns. The [combined sweep](boundary.csv) also applies 25–500 ps receiver transitions with the same 0.10 ns early edge. At 1.50 ns maximum receiver arrival the wider repair leaves SS setup +145 ps and hold +4.35 ps, and FF hold +6.61 ps. At 1.75 ns SS setup is −105 ps. [Latest SS request and commit](ports.csv) are 3.065 and 2.458 ns. [Bridge sink costs](sinks.csv) reach 41.13 fF for three data inputs and 65.35 fF for nine error inputs, excluding external wires.

[Loaded power](loaded.csv) at 1.50 ns uses TT 1.20 V / 25 °C, SS 1.08 V / 125 °C and FF 1.32 V / −40 °C. The clock is propagated for timing and a virtual reference allows measured gate VCD edges to drive power. All 34,159 PAIRWIDE pin activities were annotated. The 42 missing parasitic drivers are disconnected dummy clock outputs. TT random, correlated and quiet total 7.154, 6.874 and 1.090 mW. This is estimated global-route RC with isolated output loads. The [external handoff](../../reduction/handoff/README.md), extracted clock and data routes, physical glitch power and chip integration require separate checks.

## Reproduce

Use `sh verify.sh` for the independent product tests and saved CSV checks with Python 3 and Icarus. For a rebuild set `PDK` to the [pinned ICsprout55 directory](../../../reader-prototype/digital/README.md) and `OR_BIN` to OpenROAD dcf3613. Use Yosys c12172f and Icarus 13. Run `sh run.sh`. This keeps intermediate layouts, traces and logs in a unique temporary directory. Optionally point `FOLD` to the rebuilt join driver directory containing gates.v. To reduce existing logs run `python3 -B archive.py "$SCRATCH"` and `python3 -B interface.py "$SCRATCH"`.
