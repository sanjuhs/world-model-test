# Can fewer groups sustain 150 tokens/s?

[Overview](../README.md) · [Timing and RTL tests](README.md) · [Operating points](cost.csv) · [Assumption changes](alternatives.csv) · [Reply deadlines](deadlines.csv) · [Published acceptance inputs](../acceptance/README.md)

**A 56-group reader can average 152.95 tokens/s in this simulation, at 1.516–1.565 W projected input.** It has 1,792 data contacts and must sustain 2 Gb/s per wire throughout each burst. At 85% wire availability, a 64-group option projects **154.93 tokens/s at 1.587–1.637 W**. Neither provides 150 tokens/s for 95% of the replies. The 72-group option at the slower issue cadence clears that speed criterion, with 4,082 of 4,096 replies on time and zero meeting 1 W.

These rates are for one sequence, a 2,048-token prefix and 512 new tokens. Prefill is excluded. The table assumes 85% conditional acceptance for both proposals by a 100M drafter. The fast reader assumes parallel destinations, complete local data service and no retry. The circuit estimates use public libraries, placed designs, estimated routing and functional switching activity. No complete chip or language model ran at these speeds.

## Trade space

Each period P is in 6 ns cycles per trio, even when P is below the fixed release offset of 196. A group carries 32 data wires. The quoted rate is the aggregate of all replies, followed by the fifth percentile. Power includes conversion once at 90% efficiency. The ranges show correlated and random input data. Neither column includes a physical guarantee of storage packaging, clock recovery or voltage-domain crossing.

| Model | Groups | P | Wire occupancy | Tokens/s mean / p05 | Component estimates | With optimistic storage and reader targets |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 48 | 196 | 70.4% | 107.93 / 100.45 | 1.175–1.210 W | 0.982–0.989 W |
| 8B | 56 | 163 | 84.7% | 138.61 / 129.10 | 1.424–1.469 W | 1.204–1.213 W |
| 8B | 56 | 138 | 100% | 152.95 / 142.49 | 1.516–1.565 W | 1.297–1.307 W |
| 8B | 64 | 163 | 84.7% | 154.93 / 144.34 | 1.587–1.637 W | 1.339–1.348 W |
| 8B | 72 | 163 | 84.7% | 170.51 / 158.90 | 1.748–1.803 W | 1.471–1.482 W |
| 8B | 84 | 163 | 84.7% | 192.44 / 179.43 | 1.971–2.033 W | 1.654–1.666 W |
| 14B | 96 | 196 | 70.4% | 114.92 / 106.97 | 2.118–2.183 W | 1.741–1.754 W |
| 14B | 96 | 138 | 100% | 140.52 / 130.88 | 2.406–2.486 W | 2.035–2.051 W |

Both columns replace the earlier [activation controller](../predictive/activation/README.md) with predictive ASAP7 logic. That cuts the 48-group case by **57.2 mW**, explaining the apparent return to under 1 W at optimistic prices. The [earlier 7 nm substitution](../predictive/README.md) covered only arithmetic, local reduction, packing and the bridge. This iteration also reserves a full serializer drain at each projection. The clocked state, arithmetic and fill work are otherwise comparable. The 48-group design needs 17.37 ms for weight issue, fill, dispatch and drain per verification, plus 4.81 ms for attention and 1.58 ms for the draft.

- The component column combines [ASAP7 digital endpoints](../predictive/reader/README.md), 2 fF TX and 30 fF RX loads, [55 nm analog estimates](../analog/README.md), 0.60 mW per phase endpoint and the [small 55 nm ROM event](../../reader-prototype/rom/README.md) of 0.12915 pJ per bit. It is a mixed-technology costing experiment. A direct 0.70 V to 1.20 V connection is unqualified. The TX load is a placeholder for the serializer input. Full-size ROM decoding, address distribution, wake, level shifting and analog remapping need separate tests.
- The optimistic column replaces those charges with 0.070 pJ per stored bit, 0.080 pJ per raw bit and 1 mW/group. This includes the endpoint and phase circuitry in a single allowance. It assumes reliable service without restarts. No characterized 28 nm or 7 nm ROM supports this price in the study.
- The controller and the other predictive blocks use the typical 0.70 V view. Both cases retain [55 nm SRAM events](../activation/storage/views.csv) and the 65-bit reduction ring, plus unverified costs of KV, attention, the drafter, standby and common circuitry. The 100M draft fee assumes serial state catch-up, one shared prefix read and the earlier four-slot attention proxy. Positive timing in separate blocks cannot close their assembled interface. Attention and draft time stay fixed as the transfer period changes.
- At P=138, 56 groups deliver 441.51 GB/s of frame payload during bursts. Seven independent terminal paths are needed for the nominal schedule. Four consumers and 7 × 32-entry FIFOs give **152.92 tokens/s and 1.576 W** on random traffic with a two-bank fee per queue. Arbiters, routes, tags and a real concurrent FIFO still need implementation. A single ideal serial consumer reduces the rate to **70.47 tokens/s** even with free queue storage. At 1.010 W it also misses the power requirement.

## Energy correction

The digital endpoints process three frames per group per trio. Multiply incremental mW by P × 6 ns to get pJ, then multiply by groups, trios and passes and divide by 10⁹ to get mJ. The initial calculation used the wrong time conversion and omitted the number of trios. Correcting both adds 31.47 mW to the 56-group random estimate. The [new regression](test_cost.py) independently prices 4.25 useful bits per padded weight for every group and pass against the [gate replay](../predictive/reader/pairs.csv). It also matches the quiet reference to the period. Under sustained issue at P=138 the base RX costs 1.563 W system-wide versus 1.565 W for the gated RX. The optimistic targets do not use that physical endpoint calculation.

## How far from 1 W?

For the 56-group case at full wire occupancy and random input the [component table](cost.csv) reports **10.23 mJ per emitted token**. At 150 tokens/s the allowed input is 6.67 mJ. This design cannot close the gap through a cheaper ROM read alone.

| Contribution | Input mW |
|---|---:|
| Arithmetic, folding, bridge and packing, dynamic plus idle | 415.9 |
| ROM reads | 294.9 |
| Data switching and reader circuitry | 369.3 |
| Attention, draft and KV | 236.2 |
| Activations, broadcast, buffers and ring | 114.5 |
| Common allowance and storage retention | 134.5 |

Holding every other charge fixed leaves **98.9 mW** for the combined ROM reads and full interface. The estimate is 664.1 mW. Raising phase power to 2 mW per end pushes total input to 1.739 W. A 9-bit average cache with independent clock stops still gives 1.492 W. Even the optimistic reader and ROM plus those two concessions need 1.233 W.

At 48 groups, P=196, the optimistic random case leaves just **10.66 mW** for all other costs. Three cache reads instead of one raise it to **1.102 W**. The component case exceeds 1 W even with zero ROM read energy at unchanged interface cost. These are budget thresholds, separate from any real process limit.

## Does the draft actually deliver?

[Published two-position acceptance inputs](../acceptance/README.md) from two 8B ShareGPT benchmarks reduce the 56-group result. Only the first two cumulative position rates were used. All cases retain the 100M draft cost and the same synthetic rejection bursts.

| Input rates | 48 groups, P=196 | 56 groups, P=138 | 64 groups, P=163 | 56-group replies at 150 tokens/s |
|---|---:|---:|---:|---:|
| Assumed 85% per proposal | 107.93 | 152.95 | 154.93 | 2,892 / 4,096 |
| EAGLE3 ShareGPT | 95.34 | 135.37 | 137.13 | 6 / 4,096 |
| DFlash ShareGPT | 100.48 | 142.59 | 144.45 | 453 / 4,096 |

The draft architectures and original proposal counts differ. The referenced weights have about 950M and 1,049M serialized bfloat16 elements. Their measured rates cannot be assumed for our 100M drafter. The table is a stress test of acceptance alone. Validation needs per-pass tokens and energy from the intended quantized model pair on representative prompts.

## Reproduce

Run `python3 -B cost.py`, `python3 -B frontier.py` and `python3 -B test_cost.py`. These [calculations](cost.py) consume 120 scheduled passes and produce 984 operating points plus 468 sensitivities. The [deadline calculation](frontier.py) produces 996 scenarios and counts each reply separately. When pacing a reply, it bills the enabled idle floor for any unused deadline time, even under the clock-stop sensitivity. A late reply stays late. [Independent checks](test_cost.py) reconcile the previous 196-slot result with the explicit tail adjustment. Use `sh verify.sh --full` for the RTL and scheduler checks.
