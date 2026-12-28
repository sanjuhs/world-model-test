# Can a removable model run at 150 tokens/s under 1 W?

[Player project](../README.md) · [Cloud evidence](cloud/README.md) · [55 nm budgets](system.csv) · [Mixed-node study](targets.md) · [Fixed hardware stress tests](boundary.csv) · [Reproduce](verify.sh)

**No tested implementation meets 1 W at 100–150 tokens/s.** A storage-only 55 nm cartridge with 1,792 data wires and a mixed-node player averages **152.95 tokens/s at 3.16–3.21 W** with a continuous 500 MHz storage clock. Stopping that clock during attention and drafting projects 2.81–2.85 W if restart is free. The [clock study and power breakdown](striped/clocked.md) include inference. At 107.93 tokens/s the estimate is 2.50–2.53 W continuously clocked. The 14B reference at 114.92 tokens/s needs 4.71–4.77 W and exceeds the area of the disc.

[![Power by reader size and function](striped/power.png)](striped/clocked.md)

Only 2,892 of 4,096 synthetic replies sustain 150 tokens/s at 56 groups. The 72-group design reaches 170.51 tokens/s and 4,082 timely replies at 3.43–3.48 W. Both rely on 85% conditional draft acceptance and separately modeled blocks. They have no complete chip timing or physical measurements. The [direct 10 tokens/s case](striped/clocked.md) reaches 1.17 W on random traffic even with free storage clock stops. Earlier subwatt estimates used assumed read costs or omitted physical wiring.

**For a [minimum speed across three draft scenarios](striped/clocked.md#if-150-tokenss-is-a-minimum)**, 48 groups at full issue clear 100 tokens/s on every sampled reply at up to 2.815 W mean input. Clearing 150 on every sample needs 84 groups and 2,688 data contacts at up to 4.166 W mean input. These are 512-token reply averages.

**Cheaper cartridges.** A standard flash card could [load weights once into the player](resident/README.md). The 56-group player would still need about 257 GB/s sustained and 448 GB/s during bursts, within 0.05355 pJ/bit for the complete replacement memory path to average under 1 W. No such memory system is demonstrated here. The [paced reply study](resident/README.md#what-if-we-deliver-early-replies-more-slowly) tests delivery at 100 and 150 tokens/s and quantifies the extra energy spent waiting.

[32-lane digital replay](striped/README.md) · [Clock fanout](striped/clock/README.md) · [Capture timing](striped/link/aperture/README.md) · [Centralized comparison](integration/README.md) · [Voltage conversion](translation/README.md) · [ROM service](storage-service/README.md) · [Rail stress](storage-service/rail/README.md) · [Collection wiring](distribution/README.md) · [Timing and terminal bottlenecks](cadence/README.md) · [Endpoint timing](predictive/reader/README.md) · [Draft-rate evidence](acceptance/README.md) · [Per-reply thresholds](cadence/deadlines.csv) · [Earlier experiments](PROGRESS.md)

<details>
<summary>Earlier estimates and the costs that changed them</summary>

**Predictive 7 nm study.** At 152.56 tokens/s the [ASAP7 logic simulation](predictive/README.md) puts dense 8B at **2.05–2.11 W** with the 55 nm reader and ROM estimates. Even assuming aggressive link and storage targets it needs **1.43–1.44 W**. At about 108 tokens/s those targets give **1.04–1.05 W**, exceeding the earlier 0.996 W once local idle power is counted. The academic model covers four logic blocks. The [55 nm RX experiment](idle-reader/README.md) separately tests what clock gating saves on the original design.

**Full-width 55 nm projection.** The [fused arithmetic engine](arithmetic/README.md) saves 0.85–0.87 W at 152.56 tokens/s. Projected 8B input is **4.89–5.01 W**, falling to 4.53–4.65 W if independent local clocks can stop in all eligible gaps. Only 2,853 of 4,096 synthetic replies sustain 150 tokens/s. At 107.95 tokens/s input is **3.44–3.52 W**. The 14B comparison is 114.92 tokens/s at **6.46–6.61 W**. These are component simulations combined with optimistic assumptions. See the [input breakdown](arithmetic/ledger.csv) and [sensitivity to draft acceptance](arithmetic/sensitivity.csv).

**Before replacing the multiplier.** The [fixed-frame reader and gated handoff](reduction/handoff/README.md) put dense 8B at **152.56 tokens/s and 5.74–5.88 W** with the available 55 nm block estimates. Granting clean clock stops gives 5.35–5.48 W. Under aggressive, unverified storage and arithmetic goals this design still needs **1.365 W**, or 0.99584 W at about 108 tokens/s. At 14B and 114.92 tokens/s the corresponding estimates are 7.59–7.76 W and 1.76 W. No hardware has established 100–150 tokens/s at 1 W.

The [gate-level replay](reduction/splice/README.md) linked nine arithmetic engines to a 32-lane reader, local reduction and one ring hop. It passed the target schedule in all three launch phases. The reader [still misses some multi-bit errors](reduction/fixed/README.md). The [trained-weight sample](reduction/samples/README.md) found a cheaper arithmetic format was ineligible on 15 of 4,160 Qwen3-8B rows. The synthetic 8B workload and the sampled Qwen model have different shapes.

After pricing the [65-bit reduction network](reduction/README.md), the dense 8B case at 152.56 tokens/s projects **5.86–5.99 W** with the simulated 55 nm blocks. Granting aggressive clock stops lowers it to **5.33–5.46 W**. With unverified advanced storage and compute prices, the same rate requires **1.365 W**. At 107.96 tokens/s those goals give **0.9958 W**, leaving only 4.22 mW for unresolved costs. At 14B and 114.92 tokens/s even the goals cost **1.760 W**. See the [rate and power chart](reduction/tradeoff.png) and [per-reply thresholds](reduction/ceilings.csv). These are synthetic projections with a 2,048-token starting prefix. No complete hardware has reached the target.

**Earlier 55 nm study before the network.** With [gated arithmetic and one SRAM per group](activation/storage/issued/README.md), the 8B speculative design at 108.33 tokens/s projects **3.61–3.72 W** using the simulated 55 nm reader, a small ROM reference, bridge and scaled MAC engines. At 153.25 tokens/s it projects **5.16–5.31 W**. Keeping aggressive advanced-node goals instead yields **0.986 W** and **1.351 W**, respectively. At 14B and 115.54 tokens/s even the aggressive case uses **1.727 W**. No complete device has demonstrated these rates or input powers.

**Lower-speed comparison.** At 10 tokens/s, [one-position decode](direct/README.md) on 384 wires projects **0.883–0.898 W** for dense 8B. The same cadence with 256 wires reaches only 7.98 tokens/s after adding attention and the reduction schedule. At 14B, 640 wires and the same cadence give 1.371–1.397 W at 10 tokens/s.

**Earlier partial estimate.** Substituting the [gated MAC](stream/clocked/README.md) alone in the original direct 8B design gives [0.792–0.809 W at 10 tokens/s with 256 wires](activation/storage/issued/direct.csv), or 0.974–0.991 W with 512. The 512-wire result is within 9 mW of the limit on random traffic. The complete integration cost remains open. See the [test history](PROGRESS.md) for what changed.

**Earlier controller estimate.** The [joint activation controller](activation/storage/controller/README.md) projects **108.33 tokens/s at 0.985 W** for 8B with optimistic storage, link and compute prices. Replacing the reader and small ROM estimates with the simulated 55 nm reference raises it to **1.342–1.381 W**. At 72 groups the model reaches **153.25 tokens/s at 1.353 W** even at design goals. These results use synthetic acceptance. The remaining wiring, memory placement, address generation and clock costs have no demonstrated allowance. A [cache precision test](cache-study/precision/README.md) found that 8-bit entries with scales every 16 channels cut cache traffic 43.75%, with 2.71% relative attention error under synthetic key outliers. Savings are excluded from these totals.

**Earlier memory check.** The [packed activation memory](activation/storage/README.md) projects **108.33 tokens/s at 0.9385 W** for 48 groups before controller costs, or **0.9573 W** with an assumed 0.05 pJ/bit extra. The earlier 112.7 tokens/s assumed a local fill rate 24 times the implemented port width at 166.67 MHz. The faster design still needs validation on real prompts and silicon.

**Earlier dense 8B target.** With 48 groups of 32 data wires, the [revised simulation](restart.md) projects **112.7 tokens/s at 0.8905 W** under aggressive mixed-node goals. It now counts a missing draft step and whole groups of frames. Of 4,096 synthetic replies, 4,072 reached 100 tokens/s below 1 W. At 64 groups the estimate is **146.2 tokens/s at 1.120 W**. These goals assume a 28 nm storage-only disc and reusable 7 or 12 nm player. Those nodes, acceptance on a trained model and physical power remain unverified.

**Local activation delivery.** A [nine-engine RTL replay](activation/README.md) cut local activation reads threefold using a 96-bit history register. In the 48-group case, budgeting 0.15 pJ/bit for local reads and 0.10 pJ/bit for writes raises 0.8905 W to **0.954 W** with sharing or **1.072 W** without it. The access prices are assumptions. Pricing the [55 nm selector](activation/physical/README.md) separately from a 0.15 pJ/bit memory-only read raises this sensitivity case to **0.987 W**.

**What breaks the target?** Using simulated 55 nm front-end costs and a small ROM reference with the same optimistic compute raises the 48-group result to **1.246–1.287 W** even with clock gating. [52 clock restart runs](phase/restart.csv) show that a persistent 1% supply shift still fails the timing screen. [Sharing one cache read](cache-study/README.md) cut counted prefix traffic threefold while preserving the synthetic attention outputs to within 4.77 × 10⁻⁷.

[Earlier memory and clock sensitivities](margins.md) · [Continuous results](continuous.csv) · [Reported corrections and reply-level tests](sustained.md) · [Revised 55 nm schedule](retimed.csv)

![Simulated block estimates and mixed-node throughput sensitivity for dense 8B](design.png)

</details>

## What changed in the hardware

| Question | Evidence and remaining limit |
|---|---|
| Can 2 Gb/s per wire work at the slow corner? | A [quarter-rate TX and RX](digital/README.md) move four bits per lane every 2 ns. Both digital blocks pass separately, with just 22.9 ps slow setup slack on TX. Four ideal phases are still needed. The [delay-line experiment](phase/README.md) missed its 20 ps spacing tolerance for every fixed-trim ±1% and ±2% supply change. |
| What happens when 32 receivers sample together? | The [array](analog/README.md) shares a resistive reference and includes signed 25 mV offsets, neighboring wires, 0.2 pF ESD load and deterministic timing stress. 18/27 hosted cases passed the initial screen. The tuned 0.8 pF hot case cleared the pad guard by only 2.12 mV. The larger 3.2 pF route raised typical data energy from 95 to 175 fJ per raw bit in a matched short replay. |
| How is a frame recognized? | [In-band tags](digital/reader.v) escape collisions, including repeated control words. A separate [optional parity check](digital/check/README.md) catches a single flip and misses two flips in one column. An extra 25 ps of RX wiring fails that checker's slow timing screen. The combined budget prices the checker, but it was tested separately from the arithmetic pipeline. |
| Can the player bypass the weight SRAM? | [Actual TX and RX RTL feeding three 166.7 MHz engines](stream/README.md) produced 768 exact scaled subtotals from 49,152 MACs in 1,644 wire clocks. The handoff still needs six 128-bit registers plus control and two-entry queues at the engines. Three consecutive activation stalls overflow a queue. The original bridge missed slow setup by 931 ps. The [retimed bridge](bridge-eco/README.md) passes by 23 ps, but 30 ps of extra input uncertainty causes failure. The reset sweep reproduces early word loss when the framed reader is bypassed. |
| What happens to standby current? | [ROM switches](rom/README.md) can cut modeled static power sharply. A separate [concurrent read and wake test](overlap/README.md) shows a supply that passed one group failed with two. In the four-group stress case, a lower-impedance supply and wider switches cleared the voltage screen by 5.32 mV. Compressing the read pulse from 1 ns to 0.75 ns at equal charge missed by 7.92 mV. |

## Earlier 55 nm estimates with ungated arithmetic

These are batch-one decode scenarios for 2,048 cached tokens. The rate sizes the design. Values are required input power **if it could sustain that rate**. Each row uses a separate group count. The two power values use synthetic correlated and random weights. There is no measured tokens/s result.

| Dense model | Tokens/s | Weight payload GB/s | Groups × 32 | Data wires | Correlated W | Random W |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 10 | 42.5 | 8 | 256 | 0.868 | 0.884 |
| 8B | 10 | 42.5 | 16 | 512 | 1.171 | 1.187 |
| 8B | 100 | 425 | 80 | 2,560 | 6.784 | 6.946 |
| 8B | 150 | 637.5 | 122 | 3,904 | 10.147 | 10.389 |
| 14B | 10 | 74.375 | 14 | 448 | 1.365 | 1.393 |
| 14B | 100 | 743.75 | 144 | 4,608 | 11.679 | 11.963 |
| 14B | 150 | 1,115.625 | 236 | 7,552 | 18.156 | 18.582 |

**Why the estimate rose.** At 8B and 150 tokens/s the scaled arithmetic and bridge alone draw 4.17 W on the internal rails. The assumed ROM reads add 1.54 W and KV traffic adds 1.29 W. These three costs dominate the 0.62 W analog data path. The former 1.13 W tile SRAM term is gone. The new arithmetic includes real scale processing, input registers, accumulator, output logic and clocked gaps that the [older small dot product](../reader-optimization/compute/README.md) did not all model.

At 10 tokens/s with 256 wires the projected 796.0 mW rail total consists of 120.7 mW reader and clocks, 275.3 mW bridge and arithmetic, 133.8 mW ROM, 106.2 mW KV and attention and 160 mW other costs. Dividing by 90% gives 884 mW input or 88.4 mJ/token. At fixed 512 wires the additional running clocks and idle engines erase that margin. A wider design could conceivably shut down unused groups. That would require re-striping data or providing access from the active groups, plus real isolation and wake control.

### Accounting rules

- [system.py](system.py) uses 4 bits plus one 16-bit scale per 64 parameters. A 136-word payload uses one comma and an optional precomputed trailer. The headline uses 136/138, then 85% scheduled service and a separate serial time allowance. These workloads assume rare escapes. No allowance guarantees recovery from corruption or unbounded stalls. Data wires exclude clocks, addresses, supplies, returns and test access.
- [Analog replay](analog/handoff.csv) is mixed with [clocked zeros](analog/idle.csv) by wire duty. Digital TX, RX and checker powers are interpolated at matching occupancy between the [zero](idle-eco/README.md), target and full-rate measurements. Bridge and arithmetic skip the parity slot and use active and quiet power. The optimistic `perfect_gate` option retains only bridge and engine leakage during gaps. The table uses `clocked`. Each group also pays 0.585 mW strobe transfer and 2 mW per endpoint including phase generation. See the 0.6–6 mW sensitivities. Typical logic is at 25 °C, analog at 27 °C, and the separate ROM stress proxy at 85 °C.
- The [16 KiB ROM reference](../reader-prototype/rom/README.md) supplies the internal read sensitivity of 0.12915 pJ/bit. The table substitutes 0.30 pJ/bit for all dynamic read and local distribution costs. Leakage and cold starts use the two-stage ×896 header proxy, six enabled and six prewarmed banks per group. The number of banks includes parity storage. The underlying memory current waveform and supply network are assumed. The ×896 device still fails some supply stresses. Three pairs provide a 6 ns nominal bank cycle. This accounts for slow memory timing in the budget without claiming electrical closure for that many banks.
- KV service uses 4 pJ/bit and an assumed 4 GB/s per group up to 256 GB/s. Attention is provisioned at four low-bit issue slots per MAC with a ceiling of 2 TMAC/s. Incremental energy uses the active-minus-idle proxy with a floor of 2 pJ/MAC. This is a resource test, with no implementation of FP16 attention. Attention and KV overlap, separate from weight streaming, with 2 µs per projection boundary. Common, miscellaneous and reserve allowances are 80, 30 and 50 mW. A uniform 90% converter efficiency applies once. The 0.30 V supply needs a real converter.
- Unpriced risks include physical array wiring and fanout, protection circuits, recovery, a locked phase loop beyond the allowance, reduction across scaled blocks, activation traffic, dequantization beyond the tested block, normalization, sampling, board losses and thermal limits. The budget includes no separate display, audio or battery management. Prefill and model insertion are outside decode. Independent blocks have estimated boundary loads and separate trees. No single extraction proves the joined design.

## What to build next

1. Keep the cartridge storage-only. Validate a 32-wire, 0.30 V coupon with a real reference and four-phase recovery. Measure supply dips and comparator errors together during activation and bank changes. Repeat on a matched fixed route and the removable seam. Use the [bench procedure](../reader-prototype/bench.md).
2. Protecting the reset window, guaranteeing activation delivery and verifying a stronger checksum before commit take priority over more wire coding. Measure power on both sides per **accepted** bit and per accepted output token.
3. Benchmark a real target/draft pair before committing to thousands of contacts. Save conditional acceptance by position, serial draft time, draft energy, actual KV transactions and quality on the intended prompts. See [the fixed-hardware rejection tests](targets.md). A 2B-active sparse model is a separate product choice.
4. For a lower-cost first product, [standard flash](../reader-14b/README.md) can hold a weight file. Copy it into fast player memory on insertion, then power down the cartridge. This avoids new masks per title. Player memory still supplies every weight pass and its power must be measured. Streaming the same file from a card on every token would require the payload rates above.

## Replay and inspect

From this directory, use Python 3.12, NumPy 2, Icarus Verilog and optionally Matplotlib. The offline checks use saved circuit and layout data. Follow the linked block instructions to rerun ngspice or OpenROAD with separately obtained models. No foundry kit is bundled.

```sh
sh verify.sh
python3 -B system.py
python3 -B split.py
python3 -B boundary.py
python3 -B retime.py
python3 -B sequence.py
python3 -B challenge.py
python3 -B continuous.py
python3 -B plot.py
```

[Cloud jobs and checksums](cloud/README.md) · [Analog plot](analog/array.png) · [Supply plot](overlap/margin.png) · [Model budget parameters](goals.csv) · [Sensitivity code](split.py)
