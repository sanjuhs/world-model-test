# Fixed 138-cycle reader with offline mask selection

[Reader RTL](reader.v) · [ROM builder](prepare.py) · [Mask choices](masks.csv) · [Serializer](serial.csv) · [Integrated timing](timing.csv) · [Faults](faults.csv) · [Abort timing](containment.csv) · [55 nm endpoint timing](../phy/timing.csv)

**Every 136-word payload fits one comma, 136 data beats and one XOR trailer, regardless of the weights.** In [the earlier path](../path/README.md) a forced escape on every weight beat pushed the first scalar as late as slot 302. Here every pattern, including that stress, produced the first scalar by slot 175 without added delay. A fixed per-phase delay met the slot 196 release. Parity checking completed at least 143 ns before first capture in the integrated RTL run.

## Why a byte is enough

The receiver treats the fourteen bits at positions 8, 12, …, 60 of a 128-bit beat as a control prefix, least significant bit first. The reserved value is `0x2ca5`. Offline, compute the [same column-wise XOR trailer](../../digital/check/README.md) over the 136 unencoded words. For each of the 137 words whose top six prefix bits match the reserved prefix, forbid the low-byte XOR mask that would make all fourteen bits match. Choose the smallest remaining byte and XOR it into positions 8, 12, …, 36 of **every** stored word including the trailer.

A word forbids at most one mask among 256. In fact, at most 136 masks are forbidden. The XOR of all 137 unencoded words is zero, so all 137 cannot have the same nonzero upper six prefix bits. [The limit case](test_fixed.py) constructs 136 different forbidden masks and checks the chosen byte 136. A separate case forces a collision only in the original trailer. Both passed the RTL serializer loopback. The Python test also recovers all 16,384 possible input prefixes.

The storage-only cartridge holds the pre-encoded words and a single byte per frame. Its TX places the mask and its complement in previously unused comma bits 64 + 4i and 96 + 4i for i = 0…7. These are all sampled in the earliest serial phase. The player checks the header, reverses the mask and accumulates XOR. No data encoder or MAC is needed on the cartridge. The TX still needs frame control, a mask read and header generation. At startup, present the mask alongside the first word. Hold that word until `in_ready`, then send one word per cycle through the trailer. Interrupting an active frame sends an abort symbol.

| Quantity | Per 4,096 weights | Unpadded 8B |
|---|---:|---:|
| INT4 weights and binary16 scales | 2,176 B | 4,250,000,000 B |
| XOR trailer | 16 B | 31,250,000 B |
| Mask | 1 B | 1,953,125 B |
| Total stored | 2,193 B | 4,283,203,125 B |

Mask storage adds 0.04596% of payload, or 0.78125% including the trailer. This assumes densely stored bytes and excludes macro alignment, addressing and projection padding. The eight extra bits are stored once and sent twice within the comma already charged. Per 32-lane group at 64 Gb/s raw, the continuous payload rate is **63.072464 Gb/s**. With three frames every 196 slow cycles it is **44.408163 Gb/s**. Those figures include weight scales and exclude the comma and trailer. The [physical endpoint estimates](../phy/pair.csv) are a separate study. Add any additional ROM accesses for fetching masks there or in a system budget.

## From comma to reduction

[The integrated bench](integrated.sv) adapts [the previous nine-engine path](../path/path.sv). One trio takes 414 fast cycles at 2 ns per beat, exactly 138 slow cycles. Four sequential trios use a one-cycle SRAM response, 128-to-96 conversion, history, nine pipelined compute engines, nine folds, a packer and one prefix-adder hop. A known injected peer exercises addition. The [replay](verify.py) checks every packed and merged value against the [independent signed integer oracle](../path/run.py), using the **original** unmasked words.

Slot zero is the slow rising edge before the TX comma. Its lead depends on launch phase. Nanoseconds below are measured from the fast TX comma edge. The table describes the first hop input sample with no intentional delay. The following hop can sample the registered result one slow slot later.

| Phase | Lead, ns | First capture, ns | Last capture, ns | Hop sample, ns | Hop slot | Dwell for slot 196 | Dwell for slot 280 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 979 | 1,027 | 1,045 | 175 | 21 | 105 |
| 1 | 1 | 977 | 1,025 | 1,043 | 174 | 22 | 106 |
| 2 | 3 | 981 | 1,023 | 1,047 | 175 | 21 | 105 |

First-row skew was zero or one slow cycle. Both scheduled releases were simulated again with those dwell values, including slot 280, the latest service before a [network spill](../banks/README.md). That leaves at least eight cycles to the packer's 114-cycle dwell limit at 196-cycle spacing. Back-to-back 138-cycle spacing uses zero dwell and permits 56 between consecutive captures. The 60 integrated runs checked 17,280 values at **each** of fold, packer and hop. These reuse five synthetic patterns across phases and timing settings. Row timestamps are in picoseconds. Release 0 denotes a zero-dwell control.

## Integrity and remaining limits

The 136 RX outputs are speculative. The receiver suppresses the trailer, pulses `commit` after the rolling XOR check and latches `rx_error` until reset on rejection. The bridge sees the sticky error, which stops downstream computation. The test observes the successful final verdict 8 ns after trailer TX. In nine negative runs a flipped trailer bit in the first, second or third frame caused a bridge abort 15–19 ns after the affected trailer. No fold, packer or hop result escaped that trio. A new test started with reset each time. The integrated harness asserts that all three decisions were already sampled before each first capture. A separate positive commit synchronizer and full recovery protocol are outside this test.

[430 direct loopback cases](faults.sv) include all 32 meaningful header bits, every single-bit position in one payload word and the trailer, and one bit in each payload beat. All tested single flips were rejected. Flipping matching mask and complement bits also failed parity, after 136 wrong speculative outputs. **Two same-column flips or swapping two words committed despite corruption.** Header padding is ignored. Missing frames, persistent faults and retry handling need separate supervision.

The [serializer loopback](tb.sv) uses the existing [behavioral frontend](../../digital/front.sv). The integrated arithmetic replay uses an ideal registered bus. Neither proves analog margins, on-board error rates, end-to-end physical timing, power or inference speed. The `limits` stimulus is an endpoint-only stress with arbitrary scale bits. The five integrated patterns preserve valid scales.

Run `python3 -B verify.py` here with Icarus Verilog 13 and Python 3.10+ to rebuild in temporary storage and compare all five CSVs. Add `--save` to update them. Run `python3 -B test_fixed.py` for five additional checks. For gate activity generation, invoke `prepare.py` in a scratch directory before running the serializer bench.
