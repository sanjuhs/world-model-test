# Can the player deliver 10 tokens/s without a draft?

[Project overview](../README.md) · [Operating points](systems.csv) · [Sensitivities](stress.csv) · [Calculator](estimate.py) · [Checks](test_direct.py)

**The strongest low-speed candidate here is dense 8B on 384 data wires at a 196-cycle issue period.** It projects 10 tokens/s at **0.883–0.898 W input**, including modeled inference and 90% conversion. Its slowest token takes 86.0 ms with concurrent KV access and attention, or 93.0 ms when these are serial. There is no measured device, and there is no allowance for every physical integration risk. This pace is a reference for the [100–150 tokens/s target](../arithmetic/README.md).

## Single-sequence test

Each new token requires one full pass over the target and no draft. Start from a 2,048-token prefix and generate 512 more. One group contains 32 data wires at 2 Gb/s each, three [signed W4 by I8 engines](../arithmetic/tree/README.md), three exact local folds, a one-position [24-word packer](packing/README.md), one [activation controller](activation/README.md) and a 65-bit reduction hop. The cartridge stores weights, binary16 scales, masks and XOR trailers. Arithmetic and mutable state are in the player.

| Model | Groups × 32 | Cycles | Fastest sustained tokens/s | Worst ms with / without overlap | Tokens within 100 ms | Input W paced to 10 |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 8 | 138 | 11.30 | 90.8 / 101.3 | 512 | 0.811–0.826 |
| 8B | 8 | 196 | 7.98 | 128.6 / 139.1 | 0 | Miss |
| 8B | 9 | 160 | 10.96 | 93.6 / 102.9 | 512 | 0.830–0.845 |
| 8B | 10 | 160 | 12.17 | 84.3 / 92.6 | 512 | 0.847–0.862 |
| 8B | 10 | 196 | 9.95 | 103.0 / 111.4 | 210 | Miss |
| 8B | 12 | 196 | 11.93 | 86.0 / 93.0 | 512 | 0.883–0.898 |
| 8B | 16 | 196 | 15.85 | 64.7 / 69.9 | 512 | 0.955–0.970 |
| 14B | 14 | 138 | 11.06 | 92.9 / 101.8 | 512 | 1.264–1.290 |
| 14B | 16 | 160 | 10.90 | 94.2 / 102.0 | 512 | 1.300–1.326 |
| 14B | 20 | 196 | 11.13 | 92.3 / 98.6 | 512 | 1.371–1.397 |

Rates and counts use overlap except in the second worst-time column. Input power spans correlated and random traffic and includes clocked idle until each 100 ms deadline. For a late token the calculator charges actual elapsed time and reports the slower rate. It gives no speed credit for getting ahead earlier. The schedule at period 138 needs full wire availability. At 160 cycles it needs 86.25%, slightly above an 85% service limit. At 196 it needs 70.41% on the wire and 69.90% in the dense engine. This last setting provides the most slack of the tested issue intervals. Waiting slots inside the recurring transfer schedule are distinct from waiting between tokens.

The earlier [256-wire estimate](../activation/storage/issued/direct.csv) assumed peak attention service and omitted the one-position collection path. At 196 cycles eight groups finish the dense work alone in 96.17 ms, leaving too little time for attention. The 12-group selection is the smallest **tested** design at this cadence that meets the deadline even with serialized attention and KV. Eleven groups were outside this sweep.

## Where the budget goes

The representative 12-group random case takes 64.26 ms for the [dense pass](route/README.md) including activation fill and drain, 19.27 ms on average for attention and 6.29 ms for cache delivery. Its concurrent case projects **89.81 mJ per output**. Pushing it to its unpaced 11.93 tokens/s brings input to **0.989 W**. These projections assume the device is already loaded and omit prefill.

| Budget, 8B on 12 groups | Input mW |
|---|---:|
| Read-only storage with leakage and wake | 149.6 |
| Analog data, forwarded clock and phase generation | 118.8 |
| TX, RX and bridge | 139.9 |
| Signed arithmetic and local scale reduction | 161.9 |
| Local activations, packer, temporary buffers, ring and broadcast | 17.3 |
| KV and attention | 132.7 |
| Common, miscellaneous and reserve | 177.8 |

The model uses 0.30 pJ per stored bit for ROM and delivery within the cartridge, 2 mW phase circuitry per end and group, 4 pJ per KV bit, a four-slot service proxy for each attention MAC and the earlier [attention energy assumption](../system.py). SRAM readout sees 112 fF external Q loading. The dynamic estimates use the driven controller's worst observed read and write increments, TT SRAM tables, launch activity and scheduled event counts. The endpoints and bridge use the [fixed-frame design](../reduction/handoff/README.md). Quiet power applies throughout service. Incremental cost per trio at periods 150 and 160 interpolates between the 138- and 196-cycle replays. Each loaded physical output is charged once.

- At 12 groups the 1 W limit requires ROM delivery **below 0.567 pJ per stored bit** if every other term stays unchanged. Raising the phase allowance to 6 mW per end instead gives 1.005 W. A 4,096-token starting prefix misses both limits at the original phase allowance. The 14B case on 20 groups already exceeds 1 W even if ROM dynamic reads were free.
- A literal replication of the [small ROM reference](../../reader-prototype/rom/README.md) would occupy about **6,423 mm²** for 8B and **11,247 mm²** for 14B. A 120 mm circle has 11,310 mm² before holes, pads, dicing, decoupling or routing. Both exceed 50% area coverage. This is an area warning about that specific macro. A different large ROM organization or stacked dies require new timing, yield, cost and power evidence.
- The route still retains a 72-cycle drain reservation, two SRAM prime cycles per projection and the stated dispatch cost. The shorter packer fits all one-position dwell times. The controller and packer have separate gate replays. Whole-player timing, cross-chip phase recovery, terminal writeback, a real address map, analog reliability, a full KV memory and trained-model latency remain open.

Run `python3 -B estimate.py` and `sh verify.sh` here. The first script produces 960 operating points and 88 stresses. The second rechecks the [route counts](route/README.md), [controller](activation/README.md), [packer](packing/README.md), table identities, saturated rates and power thresholds.
