[Gallery](../README.md)

# How fast must the player read the disc?

An 8-billion-parameter dense model at four bits per weight occupies **4 GB** before scales, padding and metadata. If the player streams every weight anew for each generated token, ten tokens per second require **40 GB/s**. Loading the model once into enough fast player RAM changes the problem completely. The cartridge then sets startup time while RAM supplies the repeated reads.

## How much fits?

The 120 mm disc leaves a gross face area of π × 60² ≈ 11,310 mm². Assume that tiled dies devote half of that face, 5,655 mm², to ROM macros. [Wang et al., ROMA, Fig. 2](https://arxiv.org/pdf/2503.12988#page=2) compare small ROM macros ranging from 21.6 to 57.8 Mbit/mm². Extrapolating gives

```
5,655 mm² × (21.6 to 57.8 Mbit/mm²) ÷ 8,000 Mbit/GB
≈ 15.3 to 40.9 GB
```

This is a geometry exercise. [ROMA's evaluation](https://arxiv.org/html/2503.12988v1#S4) uses synthesis with a 7 nm library and estimated power. Its integrated 8B example uses two-bit weights. A removable four-bit implementation would need its own layout, die yield, routing, test, packaging and heat analysis. The assumed 50% includes allowances for gaps, a hub, edge keep-out, contacts and peripheral circuitry that still need to be costed.

[Kioxia described a 1 TB UFS package measuring 9 × 13 × 0.9 mm](https://www.kioxia.com/en-jp/business/news/2024/20240423-1.html). Flash already solves the capacity problem in a tiny footprint. The case for a large stationary disc rests on parallel access, short connections to matching player electronics and a tactile way to change models.

## Time for one 4 GB read

Divide 4,000,000,000 bytes by the indicated rate. These are ideal sequential times in decimal units at rounded reference rates. The calculation ignores seeks, startup, media changes and contention. Some media would require multiple volumes. GPU rows assume weights already reside in local memory.

| Medium or device | Reference rate | Time for 4 GB |
|---|---:|---:|
| [Kansas City cassette, modified Tarbell interface](https://bitsavers.trailing-edge.com/pdf/tarbell/Tarbell_Cassette_Interface_Jan77.pdf#page=1) | 27 B/s | 4.69 years |
| [CD-ROM, 48×](https://www.lg.com/us/products/documents/LG_HE_IT_SS_BH12LS30.pdf#page=2) | 7.2 MB/s | 556 s |
| [DVD-ROM, 16×](https://www.lg.com/us/products/documents/LG_HE_IT_SS_BH12LS30.pdf#page=2) | 22.16 MB/s | 181 s |
| [Blu-ray, 1×, derived from 359.65 Mbit/s at 10×](https://www.lg.com/us/products/documents/LG_HE_IT_SS_BH12LS30.pdf#page=2) | ≈4.5 MB/s | 889 s |
| HDD, illustrative sustained rate | 200 MB/s | 20 s |
| [SATA SSD, Samsung 870 EVO](https://download.semiconductor.samsung.com/resources/data-sheet/Samsung_SSD_870_EVO_Data_Sheet_Rev1.1_230509_10129500071091.pdf#page=3) | 560 MB/s | 7.14 s |
| [Phone flash, Samsung UFS 4.0](https://semiconductor.samsung.com/news-events/tech-blog/samsung-develops-first-ufs-4-0-storage-solution-compliant-with-new-industry-standard/) | 4.2 GB/s | 952 ms |
| [Gen 3 NVMe, Samsung 970 EVO Plus](https://download.semiconductor.samsung.com/resources/data-sheet/Samsung_NVMe_SSD_970_EVO_Plus_Data_Sheet_Rev.3.0_10129514071343.pdf#page=3) | 3.5 GB/s | 1.14 s |
| [Gen 4 NVMe, Samsung 990 PRO](https://download.semiconductor.samsung.com/resources/data-sheet/Samsung_NVMe_SSD_990_PRO_Datasheet_Rev.1.0_10129514072296.pdf#page=3) | 7.45 GB/s | 537 ms |
| [Gen 5 NVMe, Samsung 9100 PRO 4 TB](https://download.semiconductor.samsung.com/resources/data-sheet/Samsung_NVMe_SSD_9100_PRO_Datasheet_Rev.2.0_10149814992944.pdf#page=3) | 14.8 GB/s | 270 ms |
| [Four NVMe drives, HighPoint Rocket 1604A](https://www.highpoint-tech.com/rocket-1604a-individual-page) | 56 GB/s | 71.4 ms |
| [RTX 4090 GDDR6X](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30) | 1,008 GB/s | 3.97 ms |
| [H100 SXM 80 GB HBM3](https://www.nvidia.com/en-us/data-center/h100/) | 3,352 GB/s | 1.19 ms |

NVIDIA rounds the H100 figure to 3.35 TB/s on the product page. The precise peak comes from its *GH200 Grace Hopper Superchip Benchmark Step-by-Step Guide*, GPU STREAM section, p. 3.

A single 14.8 GB/s drive could supply at most 3.7 full weight passes per second. Four drives at the switch card's advertised limit could supply 14. Extra sockets only help when the controllers, flash channels, switch, upstream bus and receiving memory can all sustain the load. A programmable prototype could stripe every layer across drives and prefetch the next tile into a second buffer during computation. This can hide latency, but the slowest stage still limits throughput. Even one 4 TB 9100 PRO lists 9 W average active read power in its linked data sheet, so this prototype would test scheduling and bandwidth separately from the one-watt goal.

## From 32 illustrated banks to 512 working in parallel

The early cutaway uses 32 banks to make the idea visible. The later thought experiment increases both bank count and width. Multiply simultaneous banks by bits per transfer and transfers per second, then divide by eight. Assume one transfer per clock unless a transfer rate is specified.

| Banks × bits | Rate per bank | Peak internal bandwidth |
|---|---:|---:|
| 32 × 128 | 100 MHz | 51.2 GB/s |
| 32 × 128 | 2 GT/s | 1.024 TB/s |
| 512 × 256 | 62.5 MHz | 1.024 TB/s |
| 512 × 256 | 100 MHz | 1.6384 TB/s |
| 512 × 256 | 500 MHz | 8.192 TB/s |
| 512 × 256 | 1,000 MHz | 16.384 TB/s |

**The connector sets a separate limit.** Bringing out a complete 512 × 256-bit word would take 131,072 data contacts alone. Instead, serialize each bank's stream. At 1 Gbit/s per lane and 80% useful payload, 512 lanes deliver at most 51.2 GB/s, or 12.8 full 4 GB passes per second. That matches the first row by coincidence. The 40 GB/s target needs 625 Mbit/s of payload per lane, or 781.25 Mbit/s raw at that efficiency, before model overhead. Budget separately for returns, power, clocks, controls, receiver capacity and serialization energy.

Distribute the rows of **each** weight matrix across the banks so every active layer can use the full array. For a 4,096-row matrix, each of 512 player lanes receives eight rows of weights and the same broadcast input vector. The player computes eight outputs per lane. Putting a whole layer on each bank instead would leave most banks idle as successive layers wait for one another. Irregular shapes, synchronization and small tiles reduce the fraction of peak bandwidth a real schedule can use.
