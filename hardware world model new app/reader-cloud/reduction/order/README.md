# Shortening the wait for partial sums

[Two-slot ownership](../../activation/storage/ownership/README.md) · [Row order](order.py) · [Per-projection results](projections.csv) · [Model totals](summary.csv) · [Network simulator](../network.py)

**The new order helps most at 84 and 96 groups.** At 84 groups, the longest gap between a row's first and last contribution falls from 495 to 25 trios. At 48 groups, reversing the old route already cuts most of the waiting. The new order reduces simultaneous storage further while leaving the same uniform capacity and a slightly longer drain.

## One-way simulation

Each trio issues a 24-row × 512-column chunk per group. For each row block, consecutive physical groups add three positions per row in a single forward chain, with at most 72 scalar words per burst. The baseline uses the earlier ownership order and direction +1. Reverse keeps that order and uses direction −1. Walk uses the new assignment with direction +1 only.

The table uses a 196-cycle issue period, one cycle per hop and release 156 cycles from the start of each trio. The full tables also include a 138-cycle stress period. This accounts for the 137 cycles of base framing and one integrity trailer. Forwarding issues one scalar per cycle once both inputs are available. Slot counts are independent of scalar width in this model.

| Model and groups | Worst release gap, original → walk, trios | Peak live slots, original / reverse / walk | Uniform slots per group, reverse / walk | Sum of drain tails, reverse / walk, cycles |
|---|---:|---:|---:|---:|
| 8B, 48 | 86 → 15 | 4,134 / 231 / 81 | 17 / 17 | 4,135 / 4,647 |
| 8B, 56 | 0 → 0 | 56 / 56 / 56 | 1 / 1 | 4,903 / 4,903 |
| 8B, 64 | 65 → 11 | 4,174 / 251 / 94 | 13 / 13 | 4,903 / 5,671 |
| 8B, 72 | 57 → 11 | 4,194 / 261 / 127 | 12 / 13 | 4,903 / 5,543 |
| 8B, 84 | 495 → 25 | 41,589 / 10,467 / 121 | 496 / 26 | 5,283 / 5,671 |
| 14B, 96 | 535 → 23 | 51,388 / 6,557 / 169 | 136 / 27 | 6,384 / 8,721 |

Uniform slots add the worst local and incoming depths separately across the design. A full slot stores 288 bytes at 32 bits or 576 bytes at 64 bits, before metadata. Peak live slots count simultaneous reservations across the whole network. Neither figure specifies an implemented SRAM topology. The simulator permits immediate bypass, unrestricted access to buffered packets, independent group links and final delivery without sink backpressure. Arithmetic precision, bank conflicts, physical timing and energy require separate checks.

## Mapping contract

Call `plan(rows, cols, g)` in [order.py](order.py). The result is indexed by physical group and then trio. Each entry is a pair of zero-based row block and global activation column chunk. A row block equal to ceil(rows / 24) is a trailing dummy. Suppress its outputs and transmit zero weights. Mask the inactive rows of a partial block. Freeze weights in this order and use the returned row index for the reduction tags. The previous linearly advancing row counter is insufficient.

Each group sees one or two runs of columns. Broadcast the activation vector in natural order but store the **first consumed** column at local word 0 and the second at 96. A later column can have a smaller global number. Program the compact controller's switch index to the first trio of run two, or zero for one run. Every trio still performs 96 reads. At 48 groups local writes rise from 668,160 to 741,888 per verification, at 84 groups from 1,077,504 to 1,552,128 and at 96 groups from 2,000,640 to 3,465,216. The trios, padding and broadcast duration stay unchanged. Reprice writes and output tags before claiming energy savings.

## How the moving boundary works

For Q column chunks and G groups, let d = gcd(G,Q). A full set of Q/d laps has G/d row routes, each occupying Q consecutive groups on the ring. Repeating a route assigns consecutive output row blocks to those owners. Extra rows go to evenly spaced route starts so the group loads differ by at most one. With G divisible by Q, every route fits a single lap and one local column suffices.

Otherwise, the column number changes at a boundary that advances by Q − (G mod Q) groups per lap. The advancing boundary lets a route cross physical group zero without repeating a column. Additional sets of laps begin where the preceding set stopped. The boundary traverses at most the whole ring across a projection. For 64 groups and 28 columns a backward shift of eight handles the six transitions within 48 groups. The 48-group down projection uses a quarter-turn offset for the extra rows, selected for lower queue depth. The search and checks cover the listed geometries. No global optimum is claimed.

Run `python3 -B sweep.py` to regenerate and `python3 -B -m unittest -v test_order` to verify from this folder with Python 3.10+ and NumPy. Tests decode both activation slots, verify each live contribution exactly once and check for a single contiguous chain. They rerun all 180 network comparisons using the default unbanked simulator.
