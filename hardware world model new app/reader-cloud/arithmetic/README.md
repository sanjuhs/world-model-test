# What the optimized engine saves

[Overview](../README.md) · [Engine choices](comparison.csv) · [Full input ledger](ledger.csv) · [Assumption sweep](sensitivity.csv) · [Event accounting](account.py) · [Tests](test_compare.py)

**The new engine saves 0.85–0.87 W at 152.56 tokens/s.** An 8B W4 player with the available 55 nm block estimates now projects **4.89–5.01 W at the input**. Deleting the entire new multiplier and accumulator for free still leaves **2.66–2.70 W** in that case. Reaching 1 W requires changes outside this engine as well.

## Same workload, same throughput

Each range is correlated to random synthetic traffic. The model reads a storage-only cartridge and returns a single 512-token reply after a 2,048-token prefix. A separate 100M draft proposes two tokens. The main model processes three positions in parallel. Each proposal has 85% conditional acceptance in a synthetic burst process. All rows reuse the same 4,096 replies and 90% conversion assumption. Prefill is excluded. This is a collection of circuit simulations plus system assumptions, with no full hardware or model benchmark.

| Dense model | Groups of 32 | Mean / p05 tokens/s | Previous arithmetic | New arithmetic | Also allow dedicated clock stops | Mean mJ/token, new |
|---|---:|---:|---:|---:|---:|---:|
| 8B | 48 | 107.95 / 100.48 | 4.04–4.13 W | 3.44–3.52 W | 3.22–3.31 W | 31.87–32.63 |
| 8B | 56 | 123.38 / 114.87 | 4.62–4.73 W | 3.93–4.03 W | 3.67–3.77 W | 31.88–32.64 |
| 8B | 64 | 138.24 / 128.74 | 5.19–5.31 W | 4.42–4.52 W | 4.11–4.21 W | 31.96–32.73 |
| 8B | 72 | 152.56 / 142.12 | 5.74–5.88 W | 4.89–5.01 W | 4.53–4.65 W | 32.07–32.83 |
| 8B | 84 | 172.75 / 161.00 | 6.55–6.70 W | 5.58–5.71 W | 5.14–5.28 W | 32.31–33.07 |
| 14B | 96 | 114.92 / 106.97 | 7.59–7.76 W | 6.46–6.61 W | 5.98–6.13 W | 56.18–57.52 |

At 72 groups, **2,853 of 4,096** replies meet the 150 tokens/s deadline. At 84 groups it is 4,088. No reply meets both 150 tokens/s and 1 W with these assumptions. Optional dedicated stops retain leakage in each gap. They assume independently clocked attention. The shared version leaves engine clocks on during draft and attention.

## What changed physically

- [Paired products](grouped/README.md) reuse multiples across rows. The best passing version costs 1.161–1.217 pJ per MAC above idle under the wider input timing test.
- [Signed compression and a fused accumulator](tree/README.md) remove an intermediate register stage. The first repaired build missed slow-corner setup by 96 ps with 1.50 ns latest data and up to 500 ps slew. Resizing six cells gives **+60.5 ps** setup there and still fails at 1.75 ns. The [accepted build](tree/chain.csv) is called `wide`. The table uses the [500 ps data and 300 ps activation replay](tree/slew.csv). Typical incremental cost is **0.921–0.967 pJ/MAC** above 1.067 mW per engine. The previous baseline retains its original 50 ps power replay. A matched broad input check puts that baseline at 1.387–1.444 pJ/MAC. Both comparisons give about one-third savings in this term.
- [Nine-engine replay](splice/README.md) inserts the revised gate netlist in the same group from framed TX to one registered 65-bit hop. The logical outputs and failure cases match. Gate timing depends on the separately screened windows. Zero-delay VCDs cannot establish glitch energy or clock safety after full placement.

## Where the 5.008 W goes

For 8B, 72 groups and random input, each pass takes 10.690 ms issuing weights, 0.963 ms filling activations, 4.790 ms in attention and draft work and 0.370 ms in other overhead. A pass delivers 2.565 tokens on average. Rounded component contributions below include conversion once.

| Component | Input W | Basis |
|---|---:|---|
| Signed arithmetic | 2.311 | 1.543 dynamic and 0.769 clocked idle across 648 engines |
| Local exact scale reduction and packing | 0.673 | Separate 60-bit fold and loaded serializer |
| Analog link, digital framing and clock transfer between domains | 1.155 | Loaded circuit replays, phase allowance and optimistic sleep |
| ROM read and retention | 0.317 | Small 55 nm macro event plus assumed retention per unit capacity |
| Activation path, reduction buffers, ring and multicast | 0.205 | Scheduled events, SRAM tables, simulated logic and multicast allowance |
| KV, attention, draft and common power | 0.347 | System design assumptions |

The MAC energy is charged for every padded position, including rejected proposals. No extra wire charge is applied to a loaded output. Full-size ROM distribution, cache construction, contact reliability, clock generation, deskew, phase drift, extra deskew power, gate glitches, whole-chip wiring, fault recovery, sustained thermal load and the true proposal success rate are unresolved.

## How much acceptance matters

The [sensitivity table](sensitivity.csv) recomputes both timing and energy for eight acceptance probabilities. With the **unproven** 0.070 pJ/stored bit, 0.080 pJ/raw bit and 0.20 pJ/MAC local design goals, 48 groups project 107.96 tokens/s at 0.99584 W. A decrease from 85% to 70% acceptance reduces the rate to **92.47 tokens/s at 0.997 W**. Reading the prefix three times instead of once raises the 85% case to **1.109 W**. Perfect acceptance on those 48 groups reaches only **125.16 tokens/s**. These are separate assumptions. A 9-bit average cache entry represents scaled 8-bit values, with unknown impact on accuracy. Fusing draft catch-up requires work reuse that has yet to be implemented.

## Reproduce and cross-check

Run `python3 -B compare.py`, `python3 -B account.py` and `sh verify.sh` here. For fresh circuit runs see the linked implementation pages. [compare.py](compare.py) removes the earlier active and quiet arithmetic charges and adds the new ones. [account.py](account.py) instead builds each reply from proposals, visits, catch-ups, memory events, groups, clock windows, payloads, physical activity and system assumptions. It does not import the old system totals. Each of the 42 configurations matches its own 4,096 old-plus-delta times and rail energies within 10⁻⁸ ms and mJ. The checks use the same input evidence, so a common modeling error remains possible.
