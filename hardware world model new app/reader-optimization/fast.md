[Optimization study](README.md) · [Traffic requirements](data/requirements.csv) · [Simulation code](speed.py) · [Alternative designs](alternatives.py)

# Getting one 8B stream to 150 tokens/s and beyond

**Reuse expensive memory across every cartridge.** Give the cartridge a small flash controller, model identity and a sequential transfer interface. After insertion, verify and load all weights into the player. Keep KV state, compute and writable RAM there. Stop the interface while generating. Ejection can still stop generation and clear the cached model. This preserves the physical swap experience while eliminating a 512-lane high-speed contact array and a new mask set per title.

One copy of 4.25 GB takes at least **4.25 seconds at 1 GB/s or 1.06 seconds at 4 GB/s**. These are assumed net load rates. Verification, setup and prompt processing take additional time. A 1,000-token reply reduces weight traffic across the removable joint from 4.25 TB to 4.25 GB. The player still has to move the weights internally.

## Why sharing clocks cannot solve speed

At batch one with four-bit weights and a 16-bit scale per 64 weights, one dense pass is 4.25 GB. The same pass requires 8 billion multiply-accumulates (MACs). At 2,048 context, 32 layers with 1,024-wide grouped keys and values add about 269 MB of FP16 cache traffic per token and 537 million attention MACs.

| Generated tokens/s | Weights GB/s | KV GB/s | Dense + attention GMAC/s | Raw Gb/s per wire over 512 wires¹ | Entire one-watt budget per token |
|---:|---:|---:|---:|---:|---:|
| 10 | 42.5 | 2.69 | 85.4 | 0.83 | 100 mJ |
| 100 | 425 | 26.86 | 853.7 | 8.30 | 10 mJ |
| 150 | 637.5 | 40.28 | 1,280.5 | 12.45 | 6.67 mJ |
| 200 | 850 | 53.71 | 1,707.4 | 16.60 | 5 mJ |
| 250 | 1,062.5 | 67.14 | 2,134.2 | 20.75 | 4 mJ |

¹ Weight traffic alone at 80% framing efficiency, without stalls. At 1 Gb/s per wire, 150 tokens/s would require at least **6,375 data wires** plus clocks, returns, control and power. The current 512 wires offer 51.2 GB/s.

[The streaming sweep](data/direct.csv) reruns the [original three-stage simulator](../experiments/decode.py). Keeping all other resources unchanged and increasing the line rate caps throughput at 17.65 tokens/s. Even with the bank clock doubled to 125 MHz, a 1,200 GB/s receiver, 3.072 TMAC/s peak compute, 384 GB/s cache path and fewer stalls, 12.45 Gb/s per lane gives only 128.5 tokens/s. At **16 Gb/s per lane** that hypothetical design reaches 158.5. No such high-speed circuit was simulated or qualified at 55 nm.

## Buy bandwidth once

The [Micron GDDR7 product brief, table 1](https://www.micron.com/content/dam/micron/global/public/products/product-flyer/gddr7-product-brief.pdf#page=2) lists 16 Gbit, 32-bit-wide devices with up to 128 GB/s each. [The package search](data/devices.csv) uses that as a sizing reference. It tests 60%, 75% and 85% delivery before random stalls. It assumes a controller capable of each aggregate width. The 55 nm reader does not implement a GDDR7 PHY.

| Architecture at 75% delivery | Packages / data pins | Usable GB/s | Peak TMAC/s | Tokens/s at 2k | Trade-off |
|---|---:|---:|---:|---:|---|
| W4, dense | 6 / 192 | 576 | 1.536 | 119.4 | Entry design |
| W4, dense | 8 / 256 | 768 | 2.048 | 157.0 | Small margin |
| W4, dense | 10 / 320 | 960 | 3.072 | 196.3 | 168.5 at 8k |
| W4, dense | 12 / 384 | 1,152 | 3.072 | 229.3 | More power and routing |
| W3, dense | 6 / 192 | 576 | 2.048 | 153.3 | Verify accuracy and unpack cost |
| W4, two of four weights nonzero | 6 / 192 | 576 | 1.536 | 164.2 | Requires pruning or training and sparse hardware |

**Cost decision.** Test a six-package design if 100 tokens/s is enough, or if W3 meets quality requirements. Relative to eight packages it saves two devices, 64 data connections and their routing, a 25% reduction in device count. At a quoted assembled cost of C per device the direct saving would be 2C per player. The PCB, controller, power supply and cooling change as well. A 25% system cost reduction cannot be inferred. For a strict 150-token/s minimum across longer contexts, test the ten-package equivalent first. Include controller licensing, package yield, cooling and development amortization before committing to a custom board.

For an off-the-shelf trial, [NVIDIA lists](https://www.nvidia.com/en-us/geforce/news/rtx-50-series-graphics-cards-gpu-laptop-announcements/) peak bandwidths of 896 GB/s and 960 GB/s for the RTX 5070 Ti and 5080. The 5070 Ti's announced starting price was USD 749. These peak rates require separate testing. A 960 GB/s **peak** board does not deliver the 960 GB/s **usable** scenario automatically.

A [developer's direct llama-bench report](https://github.com/ggml-org/llama.cpp/discussions/20969#discussioncomment-16447542) recorded 150.59 tokens/s on an RTX 4090 and 230.70 on a 5090 with Llama 3.1 8B Instruct Q4_K_M, CUDA 12.8, default FP16 KV, LA off and tg128. This is useful evidence that a reusable desktop player can be fast. It is a different build, quantization and short test, with no 2k or 8k guarantee. The [local synthetic timing run](local/README.md) is separate.

## How the speed search works

[1,248 scenarios](data/resident.csv) cover bandwidth, compute, context, compression and stalls. Each runs 64 synthetic single-token traces at fixed depth, with matching random draws for comparisons. One token has 32 layers, each with three groups of 40M, 30M and 180M weights. A two-buffer scheduler begins a fetch when memory and the next buffer are free. A buffer stays occupied until its compute job completes. It drains at group boundaries and pays 2 µs per boundary. Each tile of up to 2²⁰ original parameters can incur a 1 µs interruption with probability 2%. These are design assumptions.

The model uses 70% of peak MAC throughput. Dense processing and attention run in sequence. Within attention it overlaps KV movement and arithmetic and charges the longer time. Shared memory is available to each in its respective phase. It assumes an attention engine with comparable effective MAC capacity, no KV stalls, and enough local distribution and staging. It omits startup, sampling outside the barrier allowance, thermal throttling and additional controller conflicts. The 157.0 result drops to **148.3** with half-speed attention, **147.7** with four times smaller tiles, **107.6** with 10% probability of 4 µs stalls and **133.5** at 8,192 context. Each change is separate.

[The frontier table](data/frontier.csv) retains all tested pairs for which no smaller pair in both resources, or smaller in one and equal in the other, also meets the target. It uses the reciprocal of 95th-percentile latency, a slow-side rate. The first 150-token/s dense W4 point at 2k is 736 GB/s and 2.048 TMAC/s, giving 152.4 mean and 151.9 slow-side. At 1,024 GB/s and 3.072 TMAC/s it reaches 208.3 mean. At 32,768 context the first tested 150-token/s point needs 1,536 GB/s and 4.096 TMAC/s.

Use parallel memory channels mapped to row blocks within every layer, multicast the activation vector, overlap reads with dot products, and apply scales to 64-element subtotals. The 2.048 TMAC/s projection corresponds to 1,024 eight-way engines at 250 MHz, about 4.21 mm² of summed typical cell area before routing and memory. A 544 GB/s buffer from the slow reader cannot feed this design. Banks must scale with the instantaneous traffic. For 768 GB/s, the 128-bit SRAM would require 192 parallel banks per side at 250 MHz, and 256 at 1,024 GB/s. Direct delivery into smaller distributed queues is another option to test.

## Saving more memory traffic

- **Three bits per weight** with the same scales cuts 4.25 GB to 3.25 GB. A two-bit variant falls to 2.25 GB. Neither its quality nor the unpacker cost has been established.
- **Two nonzeros per quartet** require 2 GB of nibbles, 0.75 GB of three-bit position codes and 0.25 GB of scales. The ideal engine skips zeros. Retaining an 8B-shaped network with 4B nonzeros does not preserve the original trained model automatically.
- **Speculative decoding** can exchange spare arithmetic for fewer flash or DRAM reads while preserving the target sampling distribution with the correct acceptance algorithm. [Leviathan, Kalman and Matias](https://proceedings.mlr.press/v202/leviathan23a.html) describe the method. The [sensitivity sweep](data/speculative.csv) proposes k tokens and verifies k+1 positions per target pass. It charges k+1 times the target compute, assumes shared reads of weights and prior KV, and adds serial draft cost. With constant conditional acceptance p the expected output is 1 + p + … + pᵏ. At 384 GB/s and 4.096 TMAC/s, two proposals costing 0.5 ms each give 165.9 tokens/s at 70% acceptance. At 50% they give 132.6. At 70% and 1.5 ms each they give 144.1. These are assumed acceptance rates, with no draft network deployed. This option is unsuitable for a hard throughput guarantee until the actual prompts have been tested.

## Power at speed

At 150 tokens/s one watt leaves only **0.196 pJ per weight-stream bit** if every other component is free. Even the earlier assumed 0.30 pJ/bit ROM term alone would use 1.53 W. Using the 4.5 pJ/bit reference in Micron's [GDDR7 comparison](https://www.micron.com/content/dam/micron/global/public/products/product-flyer/gddr7-product-brief.pdf#page=2) as an illustrative coefficient on 637.5 GB/s of weights plus 40.28 GB/s of KV gives **24.4 W for memory traffic**. Actual interface and workload energy can differ.

[The fast power scenarios](data/fast_power.csv) replace the low-rate ROM, wire and KV terms with a single memory coefficient, then add active and idle dense arithmetic, separate attention and the existing control allowances. The 2k, 150-token/s, random-data example gives **25.87 W subtotal**, before local staging, PHY costs outside the coefficient, conversion and cooling. It combines independent component assumptions. It is neither a measured GPU draw nor a complete ASIC design.
