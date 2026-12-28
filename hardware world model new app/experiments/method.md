[Results and reproduction](README.md) · [Circuit method](slice.md) · [Original proposal](../notes/reader-proposal.md)

# How the decode simulation works

The experiment asks how fast a particular *schedule* could run and what energy costs it could tolerate. No language model was executed. The workloads are synthetic, the timing is a discrete-event model, and the energy coefficients are deliberately adjustable assumptions. The electrical study separately computes signal energy from its assumed circuit.

## Work per token

Use decimal units, batch one and a fixed cache length. A trial decodes one additional token at that length. It does not grow the cache between trials. The synthetic sizes include exactly one dense multiply-accumulate (MAC) and one four-bit weight read per parameter per token. One 16-bit scale per 64 weights adds 6.25% to packed weight bytes. The scaling is continuous, so the last partial group does not incur extra padding. No compression, speculative decoding, sparsity or persistent copy of the full weights in player RAM.

| Parameters | Layers L | Hidden width D | KV width K | Weights with scales | KV read + write at 2,048 | Near-ROM connector payload |
|---|---:|---:|---:|---:|---:|---:|
| 1B | 16 | 2,048 | 512 | 0.53125 GB | 67.14 MB | 0.426 MB |
| 3B | 24 | 3,072 | 512 | 1.59375 GB | 100.71 MB | 0.934 MB |
| 8B | 32 | 4,096 | 1,024 | 4.25 GB | 268.57 MB | 1.704 MB |

For context length C, read the prior keys and values and write one new pair in 16-bit format. That costs `4 L K (C + 1)` bytes. Approximate score and value products by `2 L D C` MACs. These model sizes and traffic dimensions are convenient scenarios, independent of any commercial checkpoint.

- **Storage only.** All weight bytes cross the connector. The player holds writable state and performs every inference operation.
- **Near ROM.** Weights stay on the disc next to the dense engines. The player still handles attention and KV. Assume three 16-bit vector round trips per layer, no per-bank duplication across the connector, and a locally fused feed-forward network. Query, key and value together take D inputs and D + 2K outputs. The output projection and fused feed-forward block each exchange D inputs and D outputs. That gives `2 L (6D + 2K)` bytes. This optimistic comparison assumes local temporary storage, fan-out and reductions. It puts compute on every cartridge.

## Schedule and timing

[decode.py](decode.py) divides each layer's parameter count into 16%, 12% and 72% projection groups for QKV, attention output and feed-forward work. Each group contains tiles of at most 1,048,576 parameters. The 8B case has 7,680 tiles. The scheduler uses the true size of every last tile.

| Stage | Default modeled service |
|---|---|
| ROM | 512 banks × 256 bits × 62.5 MHz ÷ 8 = 1,024 GB/s peak. Use 65% for 665.6 GB/s. |
| Connector | 512 × 1 Gbit/s × 80% ÷ 8 = 51.2 GB/s of payload. Framing is separate from scale bytes. |
| Receiver | 100 GB/s. The receiver streams as bits arrive, so the slower of the receiver and connector sets service time. |
| Dense and attention compute | 256 GMAC/s × 70% utilization = 179.2 GMAC/s. The near-ROM comparison assumes this rate is also available in the player for its attention phase. |
| KV | 32 GB/s. Attention can overlap the KV read and arithmetic. Charge the larger time and serialize it with dense groups. |
| Delays | 2 µs per group for a barrier. Independently delay 10% of transfers by 4 µs per event. This is a stress model for pauses, unrelated to bit errors. |

Compute service for each tile from its size and the rates above. For storage, let R, W and M be finish times for ROM, wire including receiver, and MAC. With b buffers per interface, unavailable indices equal zero.

```text
R[i] = max(R[i−1], W[i−b])         + read_time[i]
W[i] = max(W[i−1], R[i], M[i−b])   + transfer_time[i] + delay[i]
M[i] = max(M[i−1], W[i])           + compute_time[i]
```

The default b = 2 allows double buffering. Each buffer remains occupied until the next stage finishes consuming that tile. With b = 1, ROM and compute can still overlap on opposite sides of the wire. Near-ROM uses a two-stage ROM/compute recurrence with the same buffering and adds one serialized vector send and return per group. All groups drain before the next. A blocked group cannot overlap the next layer. An injected delay can be partly hidden by another active stage.

Run 32 independent fixed-context trials per case with NumPy seed 42017 plus model size in billions. Use the same draws when changing a service rate so timing comparisons are paired. Report tokens/s as 1,000 divided by mean latency in ms. The p95 describes only this small set of injected delays. It excludes device variation and operating-system latency. `ideal_dense_tps` omits fill, drain, pauses, barriers and attention. `largest_dense_demand` identifies the largest single ideal dense service time. Inspect the other columns for combined effects.

## Energy at the achieved rate

| Assumption | Nominal | Scope |
|---|---:|---|
| ROM delivery | 0.30 pJ/bit | Addressing, sensing and local delivery including the A reference, with scales |
| Compute | 2 pJ/MAC | Dense and attention MACs including local operands. Vary the near-ROM dense multiplier separately. |
| KV access | 4 pJ/bit | Read/write memory and its local path |
| Other token work | 0.375 mJ per billion parameters | Allowance for dequantization, activation movement, reductions, normalization and control |
| Shared fixed power | 80 mW | Assumed clocks, controller and leakage while decoding |
| Link fixed power | 20 mW | Always-on interface and clock bias across both sides |
| Incremental link | 1 pJ/payload bit | Net over local delivery. Includes framing, wire switching and both ends' active electronics. |

These inputs are hypotheses. In particular, a low-power part might fail to sustain the assumed throughput. The parameter grid varies costs independently to reveal sensitivity. It assigns no probabilities. Scratch capacity, real ROM periphery, clock trees, active terminations, calibration, supply conversion, thermal throttling, host software, prefill, adapter execution, display, radio, microphone and speaker demand require hardware-specific accounting. The one-watt boundary here covers modeled inference rails. A battery-powered product must reserve power for everything outside that boundary.

Let D be the sum of per-token dynamic costs in joules, F the sum of fixed costs in watts and r the lesser of requested and sustainable tokens/s. Then

```text
P(r) = F + r D
J/token = D + F/r
1 W rate ceiling = min(sustainable tokens/s, (1 W − F)/D)
net link allowance = ((1 W − F)/requested rate − nonlink dynamic J/token) / payload bits per token
```

A ceiling is an equality. For strictly less than 1 W, use headroom. The link allowance is conditional on meeting the requested rate. Negative values mean even zero dynamic transfer cost fails. Transfer energy uses each payload bit once, including model metadata. A pJ per **raw** bit would need conversion to pJ per verified payload bit, including framing and retries.

At 8B and 10 tokens/s, the nonlink dynamic terms are 10.20 mJ ROM, 16.00 mJ dense, 1.07 mJ attention, 8.59 mJ KV and 3.00 mJ other. The assumed incremental link adds 34 mJ. Fixed costs add 10 mJ/token. At full connector activity, incremental link power including bias reaches 429.6 mW. The same link averages 360 mW at target. These are burst-average and sustained rates of energy use. They do not predict transient current peaks.

[boundaries.py](boundaries.py) substitutes the [electrical study's](slice.md) C − A signal work **in place of** the aggregate link coefficient and adds one unknown active endpoint term. C − B is already inside C − A. Only cases passing the three timing guards and both comparisons' center checks enter the combined table. Each traffic type represents the entire payload including scales. Real hardware may scramble it or use different paths. The comparison assumes idle signaling is static, and scales one eight-wire result by 64 without modeling new coupling between slices.

## Reading the data

- [Proposal arithmetic](data/anchor.csv) uses the separate hypothetical integrated 0.5 W point without scales. It never enters the component budget above.
- [Operating points](data/targets.csv) include all default inputs, timing components, saturation and target fields. [Individual latencies](data/traces.csv) record all 192 reference trials.
- [Speed sweep](data/speeds.csv), [scheduling and memory variations](data/sensitivity.csv), [net transfer energy](data/link_energy.csv) and [component grid](data/cost_grid.csv) separate throughput from cost. The fast-path cases hold unit energy fixed for diagnosis, with no promise of achievable signaling or power at those speeds.
- [Rate and context crossings](data/cutoffs.csv) use bisection at fixed random draws. A blank raw rate means the target exceeds the 4 Gbit/s search range or is blocked elsewhere. A blank context means no crossing between 0 and 131,072. The 1B/5 cases remain above target throughout and 8B storage/20 stays below. Context here is a bandwidth constraint only. Available RAM and supported positional encodings may limit it sooner.
- [Signal plus electronics](data/combined.csv) gives achieved power at the achieved rate and hypothetical slice budgets at the target. [Joint limits](data/joint_limits.csv) solve for the first limiting constraint at 1 Gbit/s, using the timing boundary and the zero of the power margin. Only joint-to-ground capacitance changes. A blank load means the budget already fails with that addition set to zero. Residual joint R, L and coupling remain.
