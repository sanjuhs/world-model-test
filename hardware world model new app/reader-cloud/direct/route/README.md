# Direct decode with a small reduction ring

[Pass counts](passes.csv) · [Projection details](projections.csv) · [Scheduler](route.py) · [Independent checks](validate.py) · [Timed packets](packets.csv)

At one position and a 196-cycle issue period, the dense **8B** schedule takes **96.173 ms on eight groups**. The **14B** schedule takes **96.499 ms on fourteen groups**. That leaves 3.827 and 3.501 ms of a 100 ms token deadline for other work, including attention, KV access, output processing and control. These are scheduled dense passes at 6 ns per cycle. No power values or full-system throughput are inferred here.

| Model | Period | Fewest tested groups under 100 ms | Dense pass, ms | Activation SRAMs | Wrap SRAMs |
|---|---:|---:|---:|---:|---:|
| 8B | 138 | 8 | 67.872 | 8 | 2 |
| 8B | 196 | 8 | 96.173 | 8 | 2 |
| 14B | 138 | 10 | 95.144 | 40 | 2 |
| 14B | 150 | 12 | 86.314 | 24 | 2 |
| 14B | 160 | 12 | 92.012 | 24 | 2 |
| 14B | 196 | 14 | 96.499 | 56 | 2 |

## Schedule and carry

Use the five [original geometries](../../activation/storage/ownership/owners.py), including the synthetic head. Each group has 32 lanes. At issue index t, group k of G processes stripe and column `divmod(t*G+k,Q)`, with Q = columns / 512. Each chunk has 24 × 512 weights. A stripe can span several laps. Column zero injects a new local sum. Each later column adds the matching preceding 65-bit partial. Round the last stripe up to eight rows and retain those padding scalars, then suppress any whole dummy chunks at the network boundary.

The first scalar enters node k on edge `t*period + 196 + k`. Each hop advances one cycle. Within an issue interval the preceding group produces exactly the next group's input. If the final group is nonterminal, its partial reaches node zero at `t*period + 196 + G`. A single-port 256 × 128 SRAM records one scalar per cycle, then starts reading two cycles before the next release. The response and a new carry can be present concurrently on separate buses.

**One bank can conflict even when G exceeds Q.** With Q = 8 and G = 9, consecutive wraps overlap reads and writes by 13 cycles for 24 scalar bursts. If two consecutive carries exist and burst width exceeds G + 2, alternate banks by the receiving issue's parity. Otherwise use one bank where needed, or zero if G is a multiple of Q. The schedules meet the write-before-prefetch gap in every tested case. Each packet occupies at most 24 or 72 words. This counts complete SRAMs for the stated storage design. A smaller FIFO may be cheaper.

## Activation and serializer assumptions

A group sees columns `(k+t*G) mod Q`, cycling through Q / gcd(Q,G) slots. Broadcast each input once before the projection and write only selected destinations. Dense packing needs 32 words per 512 signed bytes, or 96 words for the three-position proxy. Banks have 256 words. A slot can straddle banks. All nodes, including those with final dummy chunks, consume the scheduled activations. At 8B and eight groups the widest projection needs seven slots or 224 words. At 14B and fourteen groups it needs 27 slots or 864 words. This requires a cyclic address generator and bank selection.

A one-position burst has up to 24 consecutive outputs. It needs a dedicated narrower packer or a static lane remap that places all three live stripes first and masks unused outputs. The [existing packer](../../reduction/packer/README.md) orders by stripe then position, so merely taking its first 24 words would lose two stripes. The baseline keeps the full **72-cycle** physical drain even at one position. It reserves 40 cycles of capture lead, so `guard_ok` requires period ≥ 40 + 72 + G − 1. Eight pass rows fail, covering 28 and 32 groups at period 138. Treat them as stress cases. The less conservative `dwell_ok` uses the [observed maximum 22-cycle wait](../../reduction/fixed/README.md) plus G − 1 against the lesser of 114 and period − 82. All rows pass that functional check.

Terminal nodes have independent sinks. A second calculation serializes all terminal bursts into one ideal FIFO consumer. Its queues and routing remain unpriced. This adds no tail beyond the conservative 72-word drain in any one-position case, although packets can still wait up to 48 cycles. Three-position traffic can overwhelm one sink. For instance, compare `single_sink_tail_cycles` with `tail_cycles` before reusing that proxy for a shared output.

## Data contract and checks

[passes.csv](passes.csv) has one row per `model_B,groups,period,positions`. All event and cycle totals include projection repeats. [projections.csv](projections.csv) gives one occurrence and its multiplier. Capacity and peak values take maxima across projections.

- `trios` counts issue periods. `padded_weights` includes every issued slot and `padding_weights` is excess over `logical_weights`.
- `fill_cycles` counts global 128-bit broadcast words. `fill_writes` and `reads` are aggregate local 128-bit activation events. `active_reads` excludes dummy chunks. `activation_macros` includes all groups.
- `source_scalars` and `merged_scalars` count injections and additions. `buffered_scalars` counts wrapped partials and equals each of `buffer_reads` and `buffer_writes`. `buffer_macros` counts only the shared node-zero banks. `max_wrap_occupancy` is peak words per bank and `read_write_overlap` is the conflict avoided by alternating banks.
- `total_cycles` sums `cycles_budget`, `fill_cycles` and `tail_cycles`. The latter drains all groups and dummy slots at every projection barrier. `useful_tail_cycles` stops at the final live hop instead. `passes_per_second` counts dense passes only.

Run `python3 -B route.py` to regenerate the two schedules. Run `python3 -B validate.py` to check them with NumPy and compare the packet logs, or add `--save` to regenerate those logs. Run `python3 -B test_route.py` for five more tests, including deliberate single-port collisions. The independent checks enumerate 14,990,880 live chunks and 587,856 carry bursts across 800 schedules before projection repeats. Eight timed scalar replays use synthetic signed integer operands, explicit two-cycle reads, port collision checks and an exact sum at every destination. They cover 1,568 sources and 24,120 merges. These are scheduling simulations with assumed one-cycle hops. They exclude physical arbitration, interconnect timing and hardware error recovery.
