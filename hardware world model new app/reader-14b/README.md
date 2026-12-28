# 14B at 100–150 tokens/s

[Model player](../README.md) · [Timing sweep](schedule.csv) · [Power sensitivities](energy.csv) · [Script](study.py)

**The key question is how often weights must cross the removable contacts.** An idealized 14 billion four-bit weights occupy 7 GB. One 16-bit scale per 64 weights increases the image to 7.4375 GB or 59.5 Gbit.

- **Flash cartridge.** Store a model file on a standard flash card. Its controller manages storage. The player loads the file into fast memory once and can switch off the card. Over a 1,000-token reply, 7.44 GB crosses the joint and about 7.44 TB moves inside the player. This requires enough fast memory for weights, context and working space. A 16 GB player offers more margin than 8 GB for a 14B model. With 7.85 GB of matrices, even the 0.40 GB FP16 cache at 2k context already puts the total above 8 decimal GB.
- **Storage-only mask-ROM disc.** Store the weights in the manufactured wiring and read them directly each token. A 1,000-token reply moves 7.44 TB across the joint. The player can avoid storing all the weights, but it needs an extremely wide interface.
- **Permanent ROM by the processor.** If the family shares one base model, store that base in the player and swap adapters on inexpensive flash. Full model changes would require different hardware or a second weight path.

[Micro Center's 32 GB five-pack](https://www.microcenter.com/product/665428/micro-center-32gb-microsdhc-class-10-u1-flash-memory-card-with-adapter-%285-pack%29?bvstate=pg%3A2%2Fct%3Ar&storeid=125) was listed at USD 34.99, about USD 7 per card before packaging. This avoids new masks and a custom die assembly per title. For example, an illustrative USD 60 premium in the reusable player breaks even after four titles if each cartridge costs USD 15 less, with savings starting at the fifth. If extra player memory costs ΔP and flash saves ΔC per cartridge, the saving exceeds that premium after more than ΔP/ΔC cartridges. No volume quotes are assumed.

[Load times](loading.csv) at 80 MB/s, an illustrative microSD speed, are at least 93 seconds. [Samsung UFS 4.0](https://semiconductor.samsung.com/news-events/tech-blog/samsung-develops-first-ufs-4-0-storage-solution-compliant-with-new-industry-standard/) at its advertised 4.2 GB/s needs 1.77 seconds. UFS is an embedded device needing a suitable host. [Samsung's 1 TB 990 PRO](https://download.semiconductor.samsung.com/resources/data-sheet/Samsung_NVMe_SSD_990_PRO_Datasheet_Rev.1.0_10129514072296.pdf#page=3) lists 7.45 GB/s and 5.4 W average active read. If simultaneous, the SSD alone spends 5.39 J on one load or 5.39 mJ per output token over 1,000 tokens. This excludes host, verification and destination writes.

## What nodes change

[TOM, Table II](https://arxiv.org/pdf/2602.20662#page=9) gives densities for conventional 2,048 × 64 compiler-generated ROMs. [Area](area.csv) divides 7,437.5 decimal MB by those densities, before wiring, spares, controls or packaging. This treats the paper’s MB as decimal. Interpreting MB as MiB would reduce these area estimates by about 4.6%.

| Process | Reference MB/mm² | ROM macro area | Share of 120 mm disc |
|---|---:|---:|---:|
| 28 nm | 1.308 | 5,686 mm² | 50.3% |
| 14 nm | Unknown | Unknown | Unknown |
| 7 nm | 4.30 | 1,730 mm² | 15.3% |

At 80 mm² of usable ROM per 100 mm² die, idealized counts are 72 and 22 before spares. A [28 nm test macro](https://yumilab.ei.st.gunma-u.ac.jp/analog/CICC2011Prog.pdf#page=19) shows 0.72 ns access at 0.85 V. Access time alone cannot establish sustained bandwidth. [Synopsys lists UMC 14FFC ROM](https://www.synopsys.com/dw/ipdir.php?c=dwc_comp_um14n0c41p10asdg101ms) without comparable public characterization. The 2 and 3 MB/mm² CSV rows are independent sensitivities. [ROMA's 7 nm evaluation](https://arxiv.org/html/2503.12988v1#S4) estimates an integrated accelerator with 1.86 GB of ROM, 304 MB of SRAM and 33.1 W using synthesis and power analysis. It does not establish isolated read energy for this 14B disc. No PDK simulation for these three nodes was performed.

## Batch-one schedule

[Requirements](requirements.csv) round to 14B or 8B. [The simulation](schedule.csv) follows [Qwen2.5-14B dimensions](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/main/config.json) with 48 layers, width 5,120, 40 query heads, 8 KV heads, FFN width 13,824 and vocabulary 152,064. Projections plus output matrix total 13.991B active weights or 7.433 GB per token. Adding the separate input embedding matrix gives 7.846 GB of stored matrices. Only one embedding row is needed per token. Small vectors, biases, padding and file overhead are omitted. No trained weights were used.

128 independent stall traces per fixed context simulate QKV, output, gate/up and down groups per layer and the vocabulary projection. Each pipeline boundary has a pair of buffers. Tiles of up to 2²⁰ weights overlap, with 2 µs per group barrier. One in 50 tiles on average sees a 1 µs delay. MAC utilization is 70%. Attention runs serially with dense groups and overlaps arithmetic with FP16 KV reads and appends, which consume 0.403 GB at 2k context or 1.611 GB at 8k. No prefill, sampling beyond the allowance, throttling or extra refresh penalty is included.

| Path | Effective source GB/s | Connector GB/s | Peak TMAC/s | Tokens/s at 2k | At 8k |
|---|---:|---:|---:|---:|---:|
| ROM with original link | 1,597 | 51.2 | 5.120 | 6.8 | 6.8 |
| ROM with hypothetical fast link | 1,597 | 1,536 | 5.120 | 166.4 | 139.1 |
| ROM with more bandwidth | 2,130 | 1,792 | 5.120 | 192.7 | 165.8 |
| Player memory | 960 | Load only | 3.072 | 111.7 | 96.5 |
| Player memory | 1,152 | Load only | 4.096 | 132.9 | 116.6 |
| Player memory | 1,440 | Load only | 4.096 | 160.4 | 137.2 |
| Player memory | 1,792 | Load only | 5.120 | 194.6 | 167.2 |

Direct designs assume 512 banks × 256 bits at 65% utilization and 100, 150 or 200 MHz. Connector rates are requirements independent of process. At 1,536 GB/s local and 5.12 TMAC/s, changing to 10% probability of 4 µs interruptions lowers the 2k result from 171.6 to 91.7 tokens/s. These are projections.

## Energy and reuse

[Micron's GDDR7 comparison](https://www.micron.com/products/memory/graphics-memory) lists 4.5 pJ/bit. Using this coefficient for 14B weights gives 26.8–40.2 W at 100–150 tokens/s before KV or compute. This coefficient is a device comparison, not a board-level measurement. A resident memory design and a per-token cartridge design pay different weight-path costs. Charge only the path actually used. Loading once saves contact traffic but may raise total energy if player memory burns more per bit than the whole ROM path.

[Energy scenarios](energy.csv) use a single combined weight-path cost including any receiver, buffering and delivery to the MAC inputs. The illustrative 1 W test assumes 90% conversion efficiency, 100 mW for other loads, 0.3 pJ/bit for KV, and 0.1 pJ/MAC at 2k context. These aggressive goals leave **93 fJ/bit at 100 tokens/s and 48 fJ/bit at 150** for the full weight path. A 0.1 pJ/bit weight path gives 1.05 and 1.51 W respectively. No reviewed node is proven to meet those goals.

[Speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html) can reuse weights. The [reuse sweep](reuse.csv) verifies two proposals plus one position with three times the arithmetic, a single main weight pass and shared prior KV. At 70% conditional acceptance the expected output is 2.19 tokens per pass. Main-model weight traffic falls to 509 GB/s at 150 tokens/s while arithmetic per output rises 37%, plus the draft. At 768 GB/s local, 6.144 TMAC/s peak and 0.5 ms per draft token, the 8k scenario gives 152.5 tokens/s. At 50% acceptance it gives 121.9. No draft model, acceptance rate or net energy savings were measured.

Run `python3 study.py` with NumPy 2.2.6 and Python 3.12 to recreate all six tables and run the consistency checks.
