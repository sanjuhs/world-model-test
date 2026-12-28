# A narrower exact local sum for restricted scale ranges

[RTL](fold.v) · [Testbench](tb.sv) · [Row preflight](eligibility.py) · [100 fF timing](handoff_timing.csv) · [Power](handoff_power.csv) · [Gate checks](handoff_replays.csv)

**At 100 fF the buffered 36-bit fold saves 34% of incremental random energy and 35% for correlated traffic relative to the [buffered unrestricted fold](../join/README.md).** At 8 billion MACs per token and 150 tokens/s the random difference corresponds to about 104 mW of active local arithmetic alone, assuming every row qualifies. The [trained-weight sample](../samples/README.md) found 15 exceptions. Model-wide eligibility remains unknown. Keep the unrestricted 65-bit path as the reference.

## Where the precision comes from

The [engine](../../stream/stream.v) supplies one signed INT4 × INT8 dot product of length 64 multiplied by a binary16 scale significand. Write that integer as `v` and the effective exponent as `e` (use 1 for subnormal or zero). The exact reference integer in units of 2⁻²⁴ is `v << (e − 1)`. Before encoding the weights, compute **one base b per full output row** as the minimum effective exponent across every 64-column block in that row. Require `1 ≤ b ≤ e ≤ 30` and `e − b ≤ 5` everywhere.

The hardware sums `v << (e − b)`. Since |v| ≤ 65,536 × 2,047, eight blocks need 36 signed bits and 28 stripes of eight blocks need 41. This bound also holds for every prefix and any ordering. The final consumer must restore `b − 1` bits of shift once per row or apply the equivalent scale. The [scoreboard](tb.sv) does this with 70-bit sign extension, comparing against the full integer sum. Hardware here ends at the sign-extended 41-bit **local** output. A narrower packer, ring, base distribution and final rescaler remain to be built and priced.

Feed the eight row bases in order on the first eight valid scalar beats of each 64-beat frame. Stalls hold the row counter. The shifted table implementation loads a clock-gated 40-bit register, then reads the saved base for each subsequent block. Results emerge on cycles 6–13 after commit. Invalid exponents, bases or shifts, bad commit positions, out-of-range inputs and upstream faults latch an error until reset. Previously committed outputs can still finish draining. Two stripes using inconsistent but individually legal bases can pass local checks and corrupt the merged answer. The offline verifier must check the **whole row**, distribute identical bases and protect that metadata.

The [eligibility screen](eligibility.csv) admitted all 1,024 ordinary synthetic rows across four widths and rejected all 1,024 rows with a deliberately enlarged scale. All accepted rows matched exactly after rescaling. The [earlier row41 software algorithm](../precision/README.md) was exact even in those outlier trials. Its looser bound exploits the actual scale values and can require a wider local accumulator. It cannot establish eligibility for this simpler circuit.

[Metadata](metadata.csv) for the synthetic 8B/48-group geometry adds 8,127,225 bits if stored once per true row, or 78,537,600 bits if repeated in each padded 24-row × 512-column assignment. The 14B/96 figures are 11,582,915 and 138,205,440 bits. Repeating costs 0.230% of padded weight-plus-scale traffic. A dedicated 128-bit transfer can hold the 120 bits for each assignment, adding eight padding bits. Three simultaneous positions could share the table via broadcast. No sideband transport, layout or timing change for this traffic is included in the totals.

## What ran

| Design and load | Cell area µm² | TT quiet / random / correlated mW | Incremental random / correlated pJ per MAC |
|---|---:|---:|---:|
| Full, 5 fF | 10,203 | 0.249 / 1.497 / 1.553 | 0.251 / 0.262 |
| Narrow shift20, 5 fF | 6,700 | 0.158 / 0.981 / 1.003 | 0.165 / 0.170 |
| [Full buffered](../join/power.csv), 100 fF | 10,562 | 0.257 / 1.533 / 1.601 | 0.256 / 0.270 |
| Narrow buffered, 100 fF | 6,899 | 0.156 / 1.001 / 1.027 | 0.169 / 0.175 |

[Seven layouts at 5 fF](timing.csv) compare full width, separate base registers and a shift register at different maximum gated-clock fanouts. Full20, split8 and split16 each fail a slow-corner rule check. The paired [power replay](power.csv) uses identical legal scalar streams, with base inputs added to narrow variants. Equal fanout 16 gives 1.059 mW random for shift16 versus 1.497 mW full. Shift20 achieves the lowest passing estimate. Its 36 gates control 640 of 658 flops. Independent [VCD counts](edges.csv) show 41,152 gated rising edges during each active window and zero while quiet.

The 5 fF design fails **74 slow-corner rule checks at 100 fF**. The [buffered reroute](drive.py) adds 37 BUFX16H7R drivers before placement. The [boundary](bridge.sdc) loads only the 36 local bits and valid. Fault, last and five sign aliases stay at 5 fF. TT 1.20 V at 25 °C, SS 1.08 V at 125 °C and FF 1.32 V at −40 °C all pass the 100 fF source screen. Minimum setup and hold slack are +580 and +10.4 ps. Loaded pins arrive at 235–1,196 ps with 60–277 ps slew, within the existing packer input window. The `to_packer_*` fields cover those pins alone. This is a load sensitivity using estimated global-route RC. A physically connected 36-bit sink and inter-block skew remain unverified.

Select `driven`, `load_fF=100`, `method=vcd_clock` in [handoff_power.csv](handoff_power.csv). The [clock methodology](../../stream/clocked/README.md) retains propagated-clock STA and uses observed VCD activity for gated power. The default estimate overcounts stopped clocks. All 6,347 pins are annotated. Three missing RC drivers are clock-balancing outputs. Each active zero-delay replay spans 274 cycles at 6 ns with 128 accepted subtotals, 16 results and 8,192 original MACs. Pay clocked idle plus the activity increment per MAC, or use the full replay average at that duty. The varied-exponent TT replay gives 1.008 mW. [Independent transition counts](handoff_edges.csv) for random traffic show 284 data and four valid flips. Adding 95 fF yields 0.01198 mW more switching by ½CV² per transition, consistent with the reported load sweep. External clocks, metadata fetch, packer, wires beyond the assigned load, delay-induced glitches and model accuracy are outside this estimate.

## Verification

Run `sh verify.sh` here with Python 3.12, NumPy and Icarus 13.0 for both RTL variants and seven numerical checks. The [primary replays](replays.csv) cover 26 cases for each of two RTL builds and seven routed netlists. The handoff repeats shift20 as a control and adds one routed netlist. Cases include uninterrupted frames, stalls, signed extremes, changing bases, span five versus six and a bad exponent on commit. The full-width reference ignores the base sideband, so it accepts otherwise valid frames rejected by the restricted mode.

Run `sh run.sh` for a rebuild with Yosys c12172f, OpenROAD dcf36133, absolute `PDK` and `OR_BIN` as in the [baseline](../fold/README.md). The new scratch directory retains logs, VCDs and netlists outside this folder. To reprocess it run `python3 -B extract.py "$SCRATCH" --handoff`, `python3 -B eligibility.py`, then `python3 -B test_narrow.py`.
