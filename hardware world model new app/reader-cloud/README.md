# Can a removable model run at 150 tokens/s under 1 W?

[Player project](../README.md) · [Cloud evidence](cloud/README.md) · [55 nm budgets](system.csv) · [Mixed-node study](targets.md) · [Fixed hardware stress tests](boundary.csv) · [Reproduce](verify.sh)

**Dense 8B at 150 tokens/s remains unproven.** The 55 nm implementation estimates **9.73–9.95 W** at that rate. The direct weight path works in functional simulation, but the handoff to the arithmetic engines fails slow-corner timing. At 10 tokens/s, a smaller 224-wire configuration projects **0.80–0.82 W** including modeled inference. Keeping 512 wires and their engines clocked costs **1.13–1.15 W**. The earlier [0.69–0.70 W scenario](../reader-recheck/README.md) omitted important costs and used a simpler compute block.

The most useful next measurement for the dense model is **how many tokens a real draft model gets accepted per verification pass**. With the [aggressive mixed-node targets](targets.md), 43 groups of 32 wires need 2.559 emitted tokens per pass, including the target token. Two proposals with equal conditional acceptance need at least 84.5% each. At 85%, the design projects 0.975 W and 150.8 tokens/s. Increasing MAC energy by 25% drops the one-watt ceiling to 141 tokens/s. No model trace, fabricated hardware or advanced-node implementation has established these inputs.

![Simulated block estimates and mixed-node throughput sensitivity for dense 8B](design.png)

## What changed in the hardware

| Question | Evidence and remaining limit |
|---|---|
| Can 2 Gb/s per wire work at the slow corner? | A [quarter-rate TX and RX](digital/README.md) move four bits per lane every 2 ns. Both digital blocks pass separately, with just 22.9 ps slow setup slack on TX. Four ideal phases are still needed. The [delay-line experiment](phase/README.md) missed its 20 ps spacing tolerance for every fixed-trim ±1% and ±2% supply change. |
| What happens when 32 receivers sample together? | The [array](analog/README.md) shares a resistive reference and includes signed 25 mV offsets, neighboring wires, 0.2 pF ESD load and deterministic timing stress. 18/27 hosted cases passed the initial screen. The tuned 0.8 pF hot case cleared the pad guard by only 2.12 mV. The larger 3.2 pF route raised typical data energy from 95 to 175 fJ per raw bit in a matched short replay. |
| How is a frame recognized? | [In-band tags](digital/reader.v) escape collisions, including repeated control words. A separate [optional parity check](digital/check/README.md) catches a single flip and misses two flips in one column. An extra 25 ps of RX wiring fails that checker's slow timing screen. The combined budget prices the checker, but it was tested separately from the arithmetic pipeline. |
| Can the player bypass the weight SRAM? | [Actual TX and RX RTL feeding three 166.7 MHz engines](stream/README.md) produced 768 exact scaled subtotals from 49,152 MACs in 1,644 wire clocks. The handoff still needs six 128-bit registers plus control and two-entry queues at the engines. Three consecutive activation stalls overflow a queue. The base bridge misses slow setup by 931 ps, and even the tighter reset variant misses by 95 ps. |
| What happens to standby current? | [ROM switches](rom/README.md) can cut modeled static power sharply. A separate [concurrent read and wake test](overlap/README.md) shows a supply that passed one group failed with two. In the four-group stress case, a lower-impedance supply and wider switches cleared the voltage screen by 5.32 mV. Compressing the read pulse from 1 ns to 0.75 ns at equal charge missed by 7.92 mV. |

## Power from the 55 nm blocks

These are batch-one decode scenarios for 2,048 cached tokens. The rate sizes the design. Values are required input power **if it could sustain that rate**. Each row uses a separate group count. The two power values use synthetic correlated and random weights. There is no measured tokens/s result.

| Dense model | Tokens/s | Weight payload GB/s | Groups × 32 | Data wires | Correlated W | Random W |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 10 | 42.5 | 7 | 224 | 0.802 | 0.817 |
| 8B | 10 | 42.5 | 16 | 512 | 1.134 | 1.149 |
| 8B | 100 | 425 | 73 | 2,336 | 6.319 | 6.469 |
| 8B | 150 | 637.5 | 119 | 3,808 | 9.728 | 9.953 |
| 14B | 10 | 74.375 | 12 | 384 | 1.239 | 1.265 |
| 14B | 100 | 743.75 | 139 | 4,448 | 11.115 | 11.378 |
| 14B | 150 | 1,115.625 | 236 | 7,552 | 17.577 | 17.971 |

**Why the estimate rose.** At 8B and 150 tokens/s the scaled arithmetic and bridge alone draw 3.97 W on the internal rails. The assumed ROM reads add 1.54 W and KV traffic adds 1.29 W. These three costs dominate the 0.61 W analog data path. The former 1.13 W tile SRAM term is gone. The new arithmetic includes real scale processing, input registers, accumulator, output logic and clocked gaps that the [older small dot product](../reader-optimization/compute/README.md) did not all model.

At 10 tokens/s with 224 wires the projected 735.5 mW rail total consists of 109.5 mW reader and clocks, 244.5 mW bridge and arithmetic, 124.9 mW ROM, 96.7 mW KV and attention and 160 mW other costs. Dividing by 90% gives 817 mW input or 81.7 mJ/token. At fixed 512 wires the additional running clocks and idle engines erase that margin. A wider design could conceivably shut down unused groups. That would require re-striping data or providing access from the active groups, plus real isolation and wake control.

### Accounting rules

- [system.py](system.py) uses 4 bits plus one 16-bit scale per 64 parameters. A 136-word payload uses one comma and an optional precomputed trailer. The headline uses 136/138, then 85% scheduled service and a separate serial time allowance. These workloads assume rare escapes. No allowance guarantees recovery from corruption or unbounded stalls. Data wires exclude clocks, addresses, supplies, returns and test access.
- [Analog replay](analog/handoff.csv) is mixed with [clocked zeros](analog/idle.csv) by wire duty. Digital TX, RX and checker powers are interpolated at matching occupancy between the two observed loads. Bridge and arithmetic use active and quiet power. The optimistic `perfect_gate` option retains only bridge and engine leakage during gaps. The table uses `clocked`. Each group also pays 0.585 mW strobe transfer and 2 mW per endpoint including phase generation. See the 0.6–6 mW sensitivities. Typical logic is at 25 °C, analog at 27 °C, and the separate ROM stress proxy at 85 °C.
- The [16 KiB ROM reference](../reader-prototype/rom/README.md) supplies the internal read sensitivity of 0.12915 pJ/bit. The table substitutes 0.30 pJ/bit for all dynamic read and local distribution costs. Leakage and cold starts use the two-stage ×640 header proxy, four enabled and four prewarmed banks per group. The number of banks includes parity storage. The underlying memory current waveform and supply network are assumed. The ×640 switch fails several shared-rail tests. The capacity study sizes the TT memory schedule only.
- The assumed player reads and appends FP16 KV at 4 pJ/bit and 256 GB/s. It performs attention at 2 pJ/MAC and 2 effective TMAC/s. Attention and KV overlap, separate from weight streaming, with 2 µs per projection boundary. Common, miscellaneous and reserve allowances are 80, 30 and 50 mW. These retain [earlier power assumptions](../reader-recheck/system.csv) while granting faster service. A uniform 90% converter efficiency applies once. The 0.30 V supply needs a real converter.
- Unpriced risks include physical array wiring and fanout, protection circuits, recovery, a locked phase loop beyond the allowance, reduction across scaled blocks, activation traffic, dequantization beyond the tested block, normalization, sampling, board losses and thermal limits. The budget includes no separate display, audio or battery management. Prefill and model insertion are outside decode. Independent blocks have estimated boundary loads and separate trees. No single extraction proves the joined design.

## What to build next

1. Keep the cartridge storage-only. Validate a 32-wire, 0.30 V coupon with a real reference and four-phase recovery. Measure supply dips and comparator errors together during activation and bank changes. Repeat on a matched fixed route and the removable seam. Use the [bench procedure](../reader-prototype/bench.md).
2. Retiming the bridge, guaranteeing activation delivery and verifying a stronger checksum before commit take priority over more wire coding. Measure power on both sides per **accepted** bit and per accepted output token.
3. Benchmark a real target/draft pair before committing to thousands of contacts. Save conditional acceptance by position, serial draft time, draft energy, actual KV transactions and quality on the intended prompts. See [the fixed-hardware rejection tests](targets.md). A 2B-active sparse model is a separate product choice.
4. For a lower-cost first product, [standard flash](../reader-14b/README.md) can hold a weight file. Copy it into fast player memory on insertion, then power down the cartridge. This avoids new masks per title. Player memory still supplies every weight pass and its power must be measured. Streaming the same file from a card on every token would require the payload rates above.

## Replay and inspect

From this directory, use Python 3.12, NumPy 2, Icarus Verilog and optionally Matplotlib. The offline checks use saved circuit and layout data. Follow the linked block instructions to rerun ngspice or OpenROAD with separately obtained models. No foundry kit is bundled.

```sh
sh verify.sh
python3 -B system.py
python3 -B split.py
python3 -B boundary.py
python3 -B plot.py
```

[Cloud jobs and checksums](cloud/README.md) · [Analog plot](analog/array.png) · [Supply plot](overlap/margin.png) · [Model budget parameters](goals.csv) · [Sensitivity code](split.py)
