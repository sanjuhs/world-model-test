# One processor, many products

[Gallery](../README.md)

The original bet was that a voice notebook, a kitchen timer and a bedside reminder could share one board. Give each device its own enclosure, controls and software. Reuse the expensive parts of local inference across the family. A removable model takes this further. A customer who buys another model keeps the processor and writable memory they already paid for.

## What counts as reuse?

| Precedent | What it tells us |
| --- | --- |
| [AMD’s semi-custom SoC for PlayStation 5](https://ir.amd.com/financial-information/sec-filings/content/0001193125-24-076535/0001193125-24-076535.pdf#page=21) | One console platform can reach very large volumes. Sony reported [50 million sold through to consumers in December 2023](https://sonyinteractive.com/en/press-releases/2023/playstation-5-50-million-sold/) and [over 100 million shipped into the channel by November 10, 2026](https://sonyinteractive.com/en/our-company/business-data-sales/). These are different sales measures. Neither reveals chip development payback. |
| Apple S5 | The [first Apple Watch SE](https://www.apple.com/newsroom/2020/09/apple-watch-se-the-ultimate-combination-of-design-function-and-value/) and [HomePod mini](https://www.apple.com/newsroom/2020/10/apple-introduces-homepod-mini-a-powerful-smart-speaker-with-amazing-sound/) used the S5 across a wearable and a speaker. |
| Google Tensor G2 | Google used the processor across the [Pixel 7a](https://blog.google/products-and-platforms/devices/pixel/pixel-7a-io-2023/), [Pixel Fold](https://blog.google/products-and-platforms/devices/pixel/google-pixel-fold/) and [Pixel Tablet](https://blog.google/products-and-platforms/devices/pixel/google-pixel-tablet/). |
| Raspberry Pi RP2040 | [Raspberry Pi reported in August 2024](https://www.raspberrypi.com/news/raspberry-pi-pico-2-our-new-5-microcontroller-board-on-sale-now/) that nearly four million Pico and Pico W **boards** had sold. It also cited third-party RP2040 uses in pinball tables and synthesizers. |

These precedents support sharing a processor. A shared *board* also needs a common power envelope, footprint, connectors and cooling solution. If a simple timer has to carry costly idle hardware, its contribution to savings could be negative.

## When does custom silicon pay back?

Compare against the best available off-the-shelf design. Divide incremental nonrecurring engineering cost (NRE) by the savings per shipped device. If savings vary by product, break-even occurs when the sum of **units × net savings per unit** across products covers NRE. Only count savings once. Include changes in assembly, test, yield and support.

| Example | Up-front cost | Savings per unit | Approximate break-even |
| --- | ---: | ---: | ---: |
| [EnSilica automotive](https://www.electronicdesign.com/technologies/embedded/article/21808278/ensilica-the-economics-of-asics-at-what-point-does-a-custom-soc-become-viable) | $1.392M including qualification | $4.03 (2.80 + 2.69 − 1.46) | 345k |
| [EnSilica wearable](https://www.electronicdesign.com/technologies/embedded/article/21808278/ensilica-the-economics-of-asics-at-what-point-does-a-custom-soc-become-viable) | $5.3M | $5.26 (7.56 − 2.30) | 1.01M |
| [imec IC-Link example](https://www.imeciclink.com/en/articles/whats-true-price-asic-unveiling-benefits-and-costs-custom-chips) | $3M | $1.90 (2.50 − 0.60) | 1.58M |
| [Raspberry Pi RP1](https://www.raspberrypi.com/news/introducing-raspberry-pi-5/) | $15M reported program cost | $3 **assumed** | 5M hypothetical |

These are scale examples in USD. A player needs its own quotes. The reusable processor can spread development costs across all compatible players, while each frozen model revision has to recover its own mask, verification and inventory costs from that revision’s cartridge sales. A programmable prototype can test demand before committing to masks.

## Cheap control electronics

The [RISC-V instruction set](https://riscv.org/about/) is royalty-free. Implementation, fabrication, packaging, firmware and testing still cost money. These historical unit-price snapshots are for controls and interfaces. None includes a complete multi-billion-parameter inference engine. Component, module and board prices cover different amounts of integration.

| Candidate | Form | Illustrative USD per unit |
| --- | --- | ---: |
| [WCH CH32V003J4M6](https://www.lcsc.com/product-detail/C5346354.html) | Bare microcontroller | ~$0.27 at 5 |
| [Raspberry Pi RP2350A](https://www.raspberrypi.com/news/raspberry-pi-pico-2-our-new-5-microcontroller-board-on-sale-now/) | Microcontroller with Arm and RISC-V options | $1.10 single, $0.80 in 3,400-unit reels at launch |
| [Espressif ESP32-C3-MINI-1-H4X](https://www.lcsc.com/product-image/C41349510.html) | [Wi-Fi and Bluetooth module](https://documentation.espressif.com/esp32-c3-mini-1_datasheet_en.pdf) | ~$2.94 single, ~$2.10 at 1,300 |
| [Seeed XIAO ESP32C3](https://www.seeedstudio.com/blog/2022/07/11/voice-needed-do-you-know-xiao-esp32c3-can-can/) | Development board | ~$5 |

An early tangent imagined a CD-shaped Meshtastic device with three preset buttons. The LoRa candidates were the [Heltec HT-CT62 module](https://heltec.org/project/ht-ct62) at $7.90 and the [Heltec WiFi LoRa 32 V3 board](https://heltec.org/project/wifi-lora-32-v3) from about $19. The idea that survived was the familiar act of swapping a disc. The model cartridge is stationary, solid-state and read electrically. It needs no mesh radio, spindle or optical pickup.
