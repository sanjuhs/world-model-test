# Feeding three arithmetic engines from one activation read

[Study](../README.md) · [RTL](share.v) · [Testbench](replay.sv) · [Replay counts](results.csv) · [Energy model](price.py) · [192 cases](price.csv)

**A single local read can serve all three striped engines if the previous word stays available.** Directly broadcasting the newest word would have delivered 516 wrong 96-bit inputs in the first random test. The buffered path returned all 2,304 expected scaled results for that test. This is a functional result with an ideal source. SRAM access time, physical fanout and energy still require validation.

**Physical follow-up.** The [55 nm selector experiment](physical/README.md) adds a separate steering and idle estimate. At 48 groups with a 0.15 pJ/bit memory-only read, projected input rises to 0.987 W. The actual RAM and end-to-end timing remain open.

**Memory follow-up.** The [single-port SRAM experiment](storage/README.md) replaces the original fill-rate and access estimates. Its 48-group packed case projects 108.33 tokens/s at 0.9385 W before controller costs.

## Why this cost matters

The [original activation budget](../challenge.py) pays for one read of each input vector and delivery to every group. The [stream engine](../stream/stream.v) uses four new 8-bit inputs for 32 MACs on each weight beat. A 4,096-MAC frame therefore consumes 128 × 32 activation bits. With three verification positions, 8B needs 24 Gbit per pass at the engine inputs before padding. The modeled multicast delivers only 20.546 Mbit × 48 groups, or 0.986 Gbit. The difference is repeated local access to the same vector. It need not cross the removable seam.

For each 64-column strip, give each of three engines a different set of eight output rows. A shared 96-bit word supplies four 8-bit values for each of the three positions. The engines share these columns across 24 rows. One group needs 42 KiB to hold the widest 8B projection vector for three positions, or 1.97 MiB across 48 groups. The source must sustain 96 bits every 6 ns per group during uninterrupted weight beats, equivalent to 2 GB/s per group. The 48-group design needs 96 GB/s of concurrent local service. The separate global fill bandwidth remains as in the original simulation.

## Why one register matters

The [bridge](../bridge-eco/bridge.v) assigns accepted body words round-robin. A comma or escape can interrupt a three-word bundle. Different engines can then require adjacent activation indices on the same slow edge. Without independent stalls, the counts of delivered words differ by at most one, and skipping scale beats preserves this bound. The new logic tracks which engines still need the previous activation. It requests a new word only when a leading engine consumes the current one. If another new word is needed before a lagging engine consumes its old one, a sticky error invalidates the transaction.

[Replay](verify.sh) uses the actual digital TX, RX, retimed bridge and nine pipelined stream engines for one group. The [generator](generate.py) computes each dot product separately in Python with signed inputs and binary16 scales. Four patterns at three launch phases covered 27,648 result comparisons and 1,769,472 MACs. Each test moved twelve physical frames and checked each logical commit and scale exponent. A negative test withheld one consumer for two consecutive read opportunities and verified the error signal.

| Pattern | Wire cycles | Simultaneous conflicting activation indices, cycles | Wrong inputs if always using newest word |
|---|---:|---:|---:|
| Random | 1,644 | 316–324 | 512–520 |
| Correlated | 1,644 | 316–324 | 512–520 |
| Mixed | 1,652 | 287–340 | 470–575 |
| Escape on every weight beat | 3,180 | 156–164 | 852–856 |

Each replay consumed **512 shared reads instead of 1,536 independent reads**. The last row intentionally violates the rare-escape throughput assumption. The checker compares the unbuffered alternative at each requested input using the same schedule, without rerunning downstream arithmetic on wrong values.

## How much read energy can the player afford?

The [power sweep](price.csv) replays the [serial draft correction](../restart.md) and the optional fused alternative. It rounds each projection to 24 rows and packs eight 24 × 64 tiles per group per trio. The synthetic output matrix absorbs the remaining parameter count. Input widths are multiples of 64. Dummy positions in the last stripe are charged at full cost. This alignment adds work in some configurations. At 48 groups, the 8B projection uses 8.04225 billion padded weights, 24.12675 Gbit at the engine ports and 8.04225 Gbit of shared local reads per pass.

| Serial draft, dense W4 | Tokens/s | Shared reads, W | Independent reads, W | Shared read ceiling, pJ/bit |
|---|---:|---:|---:|---:|
| 8B, 48 groups | 112.73 | 0.954 | 1.072 | 0.267 |
| 8B, 52 groups | 121.14 | 1.018 | 1.145 | 0.108 |
| 8B, 64 groups | 146.18 | 1.205 | 1.357 | Already over |
| 14B, 96 groups | 124.02 | 1.714 | 1.942 | Already over |

The table assumes **incremental** local read and delivery energy of 0.15 pJ/bit plus 0.10 pJ/bit for the buffer write. Both are sensitivity values. The ceiling is the exclusive mean-power break-even point with that write cost and all other goals fixed. It includes any extra steering and fanout cost on the read path. The 48-group shared case leaves 46 mW of average input margin and meets 100 tokens/s under 1 W on 4,072 of 4,096 synthetic replies. With 0.30 pJ/read bit that count falls to zero.

Keep the source read, multicast and MAC input registers in their original budgets. Charge a local access only to the extent that it is excluded from those costs. The full-buffer case stores the multicast, then reads even the first use. Directly subtracting the 0.986 Gbit fill from the read count would require a demonstrated first-use bypass. Zero prices preserve scenarios with these costs already included. The 90% regulator factor applies once. The player buffer's static power and any extra address or clock circuitry need to fit the remaining allowance.

**Limits.** The RTL replay tests one group, with a new vector ready on every required edge, no independent stalls, no optional parity trailer and no analog link. It contains a 96-bit history register and control. The source is a testbench array. Neither the external RAM nor the global multicast has been implemented or characterized. Group skew across different escape patterns needs separate scheduling. The model uses the original parity and 85% service allowances and optimistic compute and ROM goals. It makes no physical power or model-quality claim.

Run `sh verify.sh` here with Icarus Verilog 13 and Python 3. Regenerate saved counters with `sh verify.sh --save`. Rebuild the price sweep with `python3 -B price.py` and run [the tests](test_price.py) with `python3 -B test_price.py`. The parent study's verification script also runs both checks.
