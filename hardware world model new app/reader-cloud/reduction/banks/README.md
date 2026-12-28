# Packing reduction waits into single-port SRAM

[Full counts](summary.csv) · [Placements](nodes.csv) · [Projection rotations](projections.csv) · [Allocator](allocate.py) · [Port tests](test_banks.py) · [Network](../network.py)

**The 48-group forward schedule uses 42 dedicated 256 × 128 SRAMs across the player.** Provisioning six at every node would take 288. The nonuniform plan uses about 1.396 mm² of macro footprint at the [reference 55 nm area](../../activation/storage/views.csv), before wiring, controls and clock distribution.

| Model and groups | Ordered forward, macros | Original reverse, macros | Ordered if uniform | Ordered reads per pass | Reverse reads per pass |
|---|---:|---:|---:|---:|---:|
| 8B, 48 | 42 | 72 | 288 | 1,975,296 | 2,359,296 |
| 8B, 56 | 0 | 0 | 0 | 0 | 0 |
| 8B, 64 | 49 | 80 | 320 | 1,542,144 | 2,359,296 |
| 8B, 72 | 102 | 81 | 288 | 3,707,136 | 2,359,296 |
| 8B, 84 | 204 | 3,465 | 672 | 2,841,696 | 4,483,128 |
| 14B, 96 | 214 | 2,266 | 864 | 12,751,200 | 30,748,128 |

Writes equal reads for each schedule. Counts cover delayed incoming and spilled local vectors only. The aligned 56-group case needs no storage of these types in this simulation. Local capture, ring and arithmetic registers, activation SRAMs and KV cache still apply. At 72 groups the reverse schedule uses fewer macros and accesses. Compare complete designs with the [system calculation](../system_cost.py).

## Exact port contract

The fixed schedule uses 196 cycles per trio, local release offset 196 and one cycle per hop. The network simulator delays service when the two-cycle read lookahead would otherwise overlap a write. Each buffered packet contains up to 72 scalar words. One 65-bit value and a 12-bit tag occupy one 128-bit word. Each bank has slots starting at 0, 72 and 144. Its last 40 addresses stay unused.

1. Store an incoming packet only when its upstream arrival precedes the merge start. An aligned arrival can bypass. Spill a local packet when its start is **more than 84 cycles after local release**. This reserves 40 cycles for the next capture and 72 for serialization, even for a short last packet.
2. Issue one write per cycle from arrival through arrival + width − 1. Issue reads from merge start − 2 through merge end − 3 inclusive. An interval ending on a clock boundary can release its slot and port on that boundary. The assumed synchronous response pipeline retains read data independently of the SRAM after its command.
3. Place jobs by arrival, then by read time. Select the first bank with a free slot whose prior pending reads and writes avoid both new command intervals. Lifetimes can overlap across slots. **Port commands cannot overlap**, including between different slots in one bank.
4. Drain a projection before starting the next one. Size each physical node to the largest count required by any of its five projections. Where helpful, rotate an entire projection by the reported offset. Logical node k maps to (k + rotate_by) mod G. Weight layout and activation descriptors must rotate with it. This reduces ordered allocations from 216 to 204 macros at 84 groups and from 229 to 214 at 96 groups.

The per-projection lower bound sums the larger of two limits at each node, simultaneous port commands or the peak number of live packets divided by three and rounded up. The ordered 48-group down projection needs at least 41 macros by this bound and uses 42. First-fit placement and cyclic alignment are feasible constructions with no optimality guarantee.

## Validation and limits

Run `python3 -B allocate.py` to regenerate and `python3 -B -m unittest -v test_banks` to verify with Python 3.10+ and NumPy. The tests reconstruct each packet from the network event trace, replay synthetic tagged words in physical address order, check all port intervals and verify node capacity after rotation. Negative cases intentionally collide reads, writes and storage. The zero-spill case is included.

For individual transfers call `projection(rows,cols,g,layout,direction)` and pass a node's returned job list to `place`. The result includes the bank and slot for every write/read pair. Summary fields count one full weight pass including repeated layers. Per-projection rows describe one occurrence.

This is offline scheduling. It assumes deterministic timing and separate input and output routing. A runtime implementation needs sequenced command generation, tag disambiguation, bank selection, data steering and synchronization across groups. A 12-bit tag cannot uniquely identify every row block of the synthetic output head at once. Tests use full packet identities. They establish the stated port schedule and leave hardware timing, tag reuse and recovery from unexpected stalls open.
