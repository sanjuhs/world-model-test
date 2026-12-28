# Issuing three-position work every 138–196 cycles

[Whole-player results](findings.md) · [Pass counts](passes.csv) · [Projection details](projections.csv) · [Integrated RTL](slots.csv) · [Ring replay](chain.csv) · [Four consumers](sinks.csv)

The **56-group, 138-cycle** schedule completes a dense 8B verification pass in **10.754 ms** with seven concurrent terminal outputs. Four consumers and bounded queues need **10.757 ms**. One serial consumer takes at least **30.382 ms** in the modeled burst schedule. The 56-group ring needs no reduction wait SRAM when using the observed capture timing. It still needs 56 local activation SRAMs, packer storage and a destination for the results. Passes include three simultaneous positions. Accepted tokens depend on speculation, and attention, KV, drafting, control and sampling add time.

## What fits

Each group issues 24 × 512 weights every P slow cycles and consumes three 512-byte activation chunks packed together in 96 words. Three 138-beat frames at 2 ns per beat require at least 138 slow cycles of 6 ns. Every case keeps **release 196** relative to its trio, even when the next trio has already started. The clock rate is unchanged. Earlier arrivals are used only to check dwell capacity.

For 56 groups the eight-column projections have seven disjoint eight-hop chains. The 28-column down projection has two 28-hop chains. Every group reads one constant activation column per projection. The first local scalar enters its hop on slot 196 plus the hop index. One registered cycle per hop preserves alignment. A complete pass issues 11,692 trios, including 3,240 dummy group chunks and 8,045,592,576 total weight slots. At P=138 this takes 1,613,496 issue cycles, 160,512 fill cycles and 18,313 drain cycles.

| P | 56-group pass ms | Passes/s | Spare packer cycles on the down projection |
|---:|---:|---:|---:|
| 138 | 10.753926 | 92.99 | 7 |
| 150 | 11.586462 | 86.31 | 19 |
| 160 | 12.280242 | 81.43 | 29 |
| 163 | 12.488376 | 80.07 | 32 |
| 180 | 13.667802 | 73.16 | 49 |
| 196 | 14.777850 | 67.67 | 65 |

The [fixed-frame reader](../reduction/fixed/README.md) feeds the bridge and nine engines. Their outputs pass through nine folds, the [72-word packer](../reduction/packer/README.md) and a 65-bit hop. [The test](validate_slots.py) substitutes the [one-macro controller](../activation/storage/compact/compact.v) and a behavioral one-cycle 256 × 128 SRAM. It replays four identical-column vectors or two consecutive runs of two vectors. The check verifies every activation, all 384 addresses per run and the independently computed signed arithmetic. Across six periods, three phases and two payloads, 10,368 scalars passed at each of the fold, packer and merged outputs. An ideal registered wire carries the pre-encoded frames. These are functional RTL tests with synthetic data.

### Guard and negative cases

First capture is at slot 163 or 164. The first hop samples eleven cycles later plus programmed dwell. To hit slot 196 costs at most 22 dwell cycles. The packer accepts at most min(114, P − 82) dwell cycles. Thus at P=138 the 28th node uses 22 + 27 = 49 of 56 available cycles. Each replay exercised slot 196, then 223, then the latest legal slot, then 196 again. The 32-cycle guard comes from 22 dwell cycles plus ten capture cycles. In the scheduler it leaves P − 72 − 32 wait cycles after release. The study also retains the [earlier network's](../reduction/network.py) 40-cycle reservation.

- The 40-cycle guard at P=138 allows 26 cycles. Node 28 misses that window by one. At 56 groups the resulting local and incoming waits need eight reduction SRAMs, 786,432 reads and as many writes per pass. P=150 eliminates this spill even with the earlier guard.
- With the 32-cycle guard at P=138, the 72-group ordered and 96-group 14B schedules reach the legal dwell limit. There is no allowance for a late capture there. The reverse 72-group layout leaves 27 cycles but requires 18 simultaneous terminal outputs.
- A period below 138 cannot carry the three fixed frames continuously. No extra throughput is inferred by shortening the clock or hiding work across projection barriers.

| Ordered P=138, 32-cycle guard | Dense ms | Slots per activation bank, max | Wait SRAMs | Peak commands at a node per cycle | Parallel terminal outputs |
|---|---:|---:|---:|---:|---:|
| 8B, 48 groups | 12.362 | 2 | 42 | 2 | 6 |
| 8B, 56 groups | 10.754 | 1 | 0 | 0 | 7 |
| 8B, 64 groups | 9.540 | 2 | 49 | 2 | 8 |
| 8B, 72 groups | 8.604 | 2 | 112 | 4 | 9 |
| 8B, 84 groups | 7.535 | 2 | 204 | 2 | 13 |
| 14B, 96 groups | 11.722 | 2 | 284 | 4 | 11 |

## Storage, traffic and terminals

[The scheduler](schedule.py) reuses the existing [ordered assignment](../reduction/order/order.py), original reverse controls on four 8B sizes and the [packet allocator](../reduction/banks/allocate.py). Each group has a single activation macro. A maximum of two contiguous runs uses words 0–95 and 96–191, selected by one switch index. Fill finishes before consumption. Each trio performs all 96 reads even on dummy weights. The last activation fill edge can start the controller. Reduction waits use additional 256 × 128 single-port macros with three 72-word slots apiece. Writes finish before two-cycle read lookahead begins. Each bank has at most one command per cycle. Node rotation is per projection with matching frozen-weight and activation remapping. The allocator is constructive and may overprovision.

A burst has 24, 48 or 72 scalar slots, retaining eight-row padding. The packer reserves the whole 72 even for short or suppressed final work. `useful_tail_cycles` stops at the last terminal sample, while `tail_cycles` also waits out the full packer drain. `cycles_budget` equals P × trios. `total_cycles` adds fill and tail. `padded_weights` includes the logical weights. `activation_reads` and `fill_writes` are aggregate local operations. `reads` and `writes` refer only to wait storage. `macros` counts those wait banks across the rotated layout. `node_peak_ports` counts simultaneous commands across the busiest node's banks. `single_sink_tail_cycles` assumes an ideal FIFO serializing complete bursts on one consumer, with unbounded storage.

[Four-consumer replay](sinks.py) exercises the 56-group ordered schedule separately. Seven concurrent 72-word bursts deliver 504 words. Four round-robin readers drain those in 126 cycles with no same-edge bypass. The queues need at most 32 words each and 220 simultaneously. At 65 bits, seven 32-entry queues hold 1,820 bytes before tags and implementation overhead. There are 4,876,344 writes and as many reads per pass with 2,923,170 coincident read/write pairs. These queues require independent read and write capability. A different mapping of terminal nodes onto the seven queues is needed when switching between eight-column and 28-column projections. The calculation assumes that routing, arbitration and four always-ready recipients. Their hardware and energy remain open.

## Reproduction and validation

Run `sh verify.sh` for [archived consistency and port checks](check.py) with Python 3.10+ and NumPy. Run `sh verify.sh --full` with Icarus 13 for the two RTL tests and full scheduler rerun. To regenerate the CSVs invoke `python3 -B` with each of schedule.py, sinks.py, validate_slots.py and validate_chain.py followed by `--save`. The compiler and simulator use temporary directories.

[The chain test](validate_chain.py) connects every 65-bit hop in six timed projection cases, checks 82,944 terminal scalars and exercises 1,855,488 merges. Its local operands and incoming slot stores are ideal. Separate scalar replay reconstructs 291,744 buffered writes and reads in single-port command order, including source identity, row tags and offsets. A deliberately overlapping write is rejected. The full 600 projection cases check chain membership, one contribution per column, slot and port lifetimes, repeat timing and 12-bit tag overlap. Twenty 40-guard controls reproduce prior network counts and useful tails. These checks do not establish integrated physical timing, storage controller implementation, recovery from late packets or model quality.
