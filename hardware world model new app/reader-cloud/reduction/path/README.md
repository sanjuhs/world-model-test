# From TX launch to one registered reduction hop

[Timing records](timing.csv) · [Boundary tests](guards.csv) · [Integrated RTL bench](path.sv) · [Oracle and replay](run.py) · [Checks](test_path.py) · [Scheduling model](../network.py)

**Slot 196 worked for all three launch phases on random, correlated and mixed traffic.** The first scalar entered the hop at slot 174 or 175 without intentional delay. Delaying by 21–22 cycles reached slot 196. Delaying by 105–106 reached slot 280, the latest local service allowed before [the network spills a packet](../banks/README.md). An all-escape stream missed the deadline, despite exact arithmetic.

## Measured RTL event times

Each trio carries 3 × 136 body words plus three commas at 2 ns per fast beat. The slow clock period is 6 ns. Time zero for the nanosecond columns is the fast edge registering the first TX comma. **Slot 0** is the immediately preceding slow rising edge, 1, 3 or 5 ns earlier depending on launch phase. Slot 196 is 1,171–1,175 ns after the comma. Here a release is a rising edge sampling the first packed value at the hop input. A downstream register can sample the first hop result one slot later.

| Input per trio | First lane captured, ns | Last row captured, ns | First-row skew, cycles | Earliest hop slot, zero dwell | Dwell to slot 196 |
|---|---:|---:|---:|---:|---:|
| Random or quantized, no escapes | 973–977 | 1,019–1,023 | 0–1 | 174 | 22 |
| Mixed, 2 escapes | 977–981 | 1,023–1,027 | 0–1 | 174–175 | 21–22 |
| First 66 weight words escaped | 1,105–1,109 | 1,151–1,155 | 0–1 | 196 | 0 |
| First 69 weight words escaped | 1,111–1,115 | 1,157–1,161 | 0–1 | 197 | Miss |
| All 384 weight words escaped | 1,737–1,741 | 1,787–1,791 | 1–2 | 301–302 | Miss |

The table uses 196-cycle issue pacing. In the last case the transmitter actually needs 265 slow cycles per trio, slipping by 414 ns each time. The controlled sweep edits only the first N weight words per trio to require escape markers. All three phases hit slot 196 with N = 63–66. Two phases succeed at 67, one at 68, none at 69. Even 69 needs only 160 slow cycles of wire time. Counting wire bandwidth alone would miss the delivery violation. This is a counterexample for these patterns, not a universal bound for arbitrary marker placement. Preflight every frozen ROM image and its scheduled launch phase. Where needed, recode a troublesome stripe or schedule it earlier.

If S is the first capture edge, all nine lanes finish by S + 9. The packer registers the first word at S + 10 + dwell. The hop samples 72 words from S + 11 + dwell through S + 82 + dwell inclusive. The packer can take a new first capture on that last sampling edge. The effective dwell limit is the smaller of 114 and the next capture gap minus 82. With no following capture, only the hardware limit applies. The back-to-back 137-cycle random control accepted 55 and rejected 56 on the next capture. The paced control accepted 114 and rejected 115 immediately. A network postponement of 84 cycles uses 106 of those 114 slots on no-escape traffic, leaving eight. Dwell here is a per-trio bench input computed from the zero-delay trace and **replayed in RTL**. A phase-aware hardware sequencer is still required.

## Verification and scope

The bench connects the actual [digital TX/RX](../../digital/reader.v), [retimed bridge](../../bridge-eco/bridge.v), [activation feeder and history](../../activation/storage/controller/group.v), nine pipelined [engines](../../stream/stream.v), nine [local folds](../fold/fold.v), one [packer](../packer/packer.v) and one 65-bit prefix [hop](../hop/hop.v). A synchronous testbench memory supplies 384 packed 128-bit reads across two banks, with one cycle of latency. Every consumed activation is checked against the original 96-bit vectors.

The [activation stimulus](../../activation/generate.py) supplies ROM and input vectors. The oracle ignores its expected MAC outputs. It deinterleaves the physical ROM and computes signed INT4 × INT8 dot products, decoding binary16 scales to exact integer multiples of 2⁻²⁴. Four trios per run each produce 72 local values in stripe, position, row order. The first trio tests local injection. The others add a known peer operand drawn from the preceding trio and tagged for the current merge. **99 full timing runs verified 28,512 scalar results each at fold, packer and hop**, plus four separate boundary checks. Runs repeat vectors across phases and dwell settings. In the CSV, period 0 means unrestricted launches and release 0 means zero-dwell control. All absolute timestamps are picoseconds.

This is functional simulation of one group with one hop. It excludes a physical link, optional parity trailer, real SRAM delays, short packet masking, inter-group arbitration, bank spills, tag reuse, stalls and post-route timing. It supplies no new power measurement or complete inference rate. The all-escape stream still passed the arithmetic checks while missing service.

From this directory with Python 3.10+ and Icarus Verilog 13, run `python3 -B run.py` to rebuild in temporary storage and compare both CSVs. Use `python3 -B run.py --save` to update them. Run `python3 -B test_path.py` for five fast checks, including a hand-constructed negative result and the smallest positive binary16 subnormal.
