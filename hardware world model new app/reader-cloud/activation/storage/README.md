# Can a single-port activation memory keep up?

[Controller and revised power](controller/README.md) · [Selector](../physical/README.md) · [Memory characterization](views.md) · [Functional replay](replay.csv) · [256 system cases](service.csv) · [Accounting](service.py)

**The earlier 112.7 tokens/s at 0.987 W assumed every group could absorb a 64 GB/s vector fill.** A single 128-bit port at one word every 6 ns can write only 2.667 GB/s. Charging the actual fill cycles lowers the 48-group estimate to **108.33 tokens/s**. Using typical public 55 nm memory events instead of a fixed energy per bit yields **0.9385 W before packing and controller costs**. A sensitivity case adding 0.05 pJ/bit for this work reaches 0.9573 W. These are hybrid projections with the [ambitious storage, compute and inference assumptions](../../restart.md) still in place.

## Tested improvement

The 96-bit source can waste a quarter of every 128-bit row. [The converter](pack.v) packs four 96-bit outputs into three consecutive 128-bit reads. This reduces the number of 4 KiB macros per group from 14 to 11, and the 48-group macro area from 22.33 to 17.54 mm². It takes the same 42 KiB of useful data per group in either layout.

| 8B at 48 groups, typical 25 °C | Unpacked | Packed |
|---|---:|---:|
| Writes per group per pass | 214,016 | 160,512 |
| Fill time per pass | 1.284096 ms | 0.963072 ms |
| Tokens/s | 106.88 | 108.33 |
| Input W before control | 0.9430 | 0.9385 |
| mJ per accepted output | 8.823 | 8.663 |
| Replies meeting both targets out of 4,096 | 3,836 | 3,956 |

This compares the same 256 × 128 macro and the same replies. The 0.160 mJ/token advantage disappears if packing alone costs about 0.046 pJ per useful read bit more than the unpacked path. Measure this difference before choosing a format. The earlier estimate used a different memory and timing model, so a lower watt figure by itself does not demonstrate an improvement.

## Replay and failures

[Icarus Verilog](replay.py) ran [the testbench](check.sv) with eleven instances of the pinned 256 × 128 functional SRAM model. Each test fills 2,688 words, traverses 224 tiles three times in a permuted order and verifies all 10,752 output words against independent 32-bit slices. The same tests ran on a small [offline memory model](memory.sv). Both produced identical counters. The 384-bit queue counts in units of 32 bits and reserves room for an outstanding synchronous read. Its issue decision is independent of the current consume input.

Continuous demand caused two underruns without priming and one with a single priming cycle. The data eventually matched on retry, and both cases set the fault flag. Two priming cycles were sufficient for uninterrupted delivery in this test. Pausing consumption also preserved ordering. This is a functional test with no physical interconnect or timed bank selector. A 3.3032 ns worst library clock-to-Q leaves 2.6968 ns before the next register, including mux, wiring and setup. The converter's late consume-to-register path and bank-selection energy remain open.

## System accounting

All groups receive the same activation vector concurrently. The source streams into local memory before playback. No fill/read overlap is assumed. The model replaces the original 0.040128 ms of source service with the slower transfer time and adds two startup cycles per projection. Only the additional time is billed to the existing background power. The model charges the 55 nm selector once, with 8 fF outputs and running idle clocks. It replaces the hypothetical memory prices with a whole read or write event for each enabled macro and enabled leakage for the entire capacity. The 90% conversion factor applies once. It allows no extra time after a reply finishes.

| Packed 256 × 128 at typical 25 °C | Tokens/s | Before control, W | With 0.05 pJ/bit extra, W |
|---|---:|---:|---:|
| 8B, 48 groups | 108.33 | 0.9385 | 0.9573 |
| 8B, 52 groups | 116.07 | 0.9990 | 1.0192 |
| 8B, 64 groups | 138.86 | 1.1748 | 1.1990 |
| 14B, 96 groups | 115.54 | 1.6470 | 1.6824 |

Only the local SRAM corner varies. The selector stays typical and the advanced-node energy targets stay unchanged. In the 48-group case the typical 85 °C memory brings the pre-control total to 0.948 W, while fast 1.32 V at 125 °C brings it to 1.250 W. The hot fast corner has 269 mW of memory leakage alone. The sweep includes two 64-bit macros in parallel and three 32-bit macros in parallel as alternative designs. Only the packed 128-bit path received a functional replay. Memory bus drivers, global multicast layout, prefetch logic, clock loading and the full inference system remain unverified.

## Reproduce

Run `python3 -B replay.py --check`, `python3 -B service.py` and `python3 -B test_service.py` here. For the original memory model, download the three [pinned public releases](../../../reader-optimization/buffer/README.md) outside the checkout. Run `python3 -B views.py --archives "$ARCHIVES" --check` and `python3 -B replay.py --archives "$ARCHIVES" --check`. Both loaders verify the original archive digests. No vendor files are included.
