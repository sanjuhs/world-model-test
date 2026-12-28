# Tile SRAM for the 55 nm player

[Optimization study](../README.md) · [Macro inputs](inputs.csv) · [One buffer pair](estimates.csv) · [Striping](striping.csv)

**A 512 × 64 implementation adds about 116 mW and 7.96 mm² of SRAM macros** if the player stores and retrieves the entire packed weight stream once at 10 tokens/s. This estimate uses public ICsprout55 compiler models at typical process, 1.2 V and 25 °C. It includes no measured device data.

## One write and one read per delivered bit

A tile carries 2²⁰ four-bit weights plus one 16-bit scale per 64 weights, or 544 KiB. One single-port bank set fills while a separate set drains. A pair therefore holds 1,114,112 bytes. Each option needs 136 four-KiB macros per side, 272 total. Only accessed words incur a dynamic event. Enabled leakage is charged on all banks continuously, even for idle slots.

| Single-port macro and source | Minimum cycle at slowest tabulated TT point, ns | Pair area mm² | Write + read pJ/bit | Dynamic mW | Leakage mW | Total mW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [256 × 128 M4](https://github.com/openecos-projects/ics55_ecos_sram/releases/tag/sram-v1-fcf1b3cafcf2bd4e738957d55ad96d22307c1e5873f9f5f5f8733733bddecb17) | 1.698 | 9.04 | 0.2213 | 75.23 | 0.54 | 75.77 |
| [512 × 64 M8 VT2](https://github.com/openecos-projects/ics55_ecos_sram/releases/tag/sram-v1-f26a6e2bbfe719d7e91a5e05b76cf516aaea26d8552eeac0dc91d7edc2050e8e) | 1.678 | 7.96 | 0.3371 | 114.63 | 1.38 | 116.01 |
| [1,024 × 32 M4 VT2](https://github.com/openecos-projects/ics55_ecos_sram/releases/tag/sram-v1-ff959f9a32f41559cf4a9fd51fe73dc6e77b5a4ea6d874b04f53b09f0e449fda) | 2.0755 | 7.15 | 0.3596 | 122.25 | 1.79 | 124.04 |

For the 64-bit option, (12.0124 pJ write + 9.5647 pJ read) / 64 gives 0.337142 pJ per delivered bit. Multiply once by 340 Gbit/s for 114.63 mW. The total already covers 42.5 GB/s entering and 42.5 GB/s leaving. Do not multiply by two again for the two alternating sets. If a distinct second pair exists between ROM and transmitter, account for that storage separately. Count only costs outside any existing local memory or transfer allowance.

## Can the banks keep up?

At 250 MHz the three capacity-sized options can move at most 544, 272 and 136 GB/s **per side** with perfect striping. For a 51.2 GB/s input burst they need at least 13, 26 and 52 banks in parallel. All can also feed the 95.2 GB/s effective or 136 GB/s peak demand of 128 [dot engines](../compute/README.md) with scales. The narrow design has no headroom at peak. The [striping table](striping.csv) tests both 544 KiB and 136 KiB tiles, including 425 and 637.5 GB/s time averages at 100 and 150 tokens/s. Real bursts can be higher.

A separate sender buffer must absorb ROM bursts. At 665.6 GB/s even the widest option requires 167 parallel banks per side at 250 MHz, or at least 305.9 MHz with 136 banks. Restrict the source rate or redesign the buffer before assuming that throughput. The single-macro period only screens the clock. No controller, data steering, address paths, bank conflicts, ECC, clock distribution, wire loading, conversion loss or floorplan overhead is priced here. The smaller area and lower energy cases are different physical designs.

## Evidence and verification

[buffer.py](buffer.py) extracts the default enabled CLK events from the TT Liberty views. The read and write tables are flat over the listed slew points and falling energy is zero. The script checks the event energies against the rounded datasheet µA/MHz coefficients times 1.2 V, both leakage states against the datasheet and area against LEF. The timing bound takes the maximum read or write minimum period over all five slew entries. The datasheet assumes a mixed read/write workload with 50% pin switching. Actual values depend on activity. The [upstream packages](https://github.com/openecos-projects/ics55_ecos_sram) reference ICS55 PDK and IP terms. Only numerical summaries and original analysis are included.

Run `python3 buffer.py --check` here for an offline check. For independent source verification, place the three linked release archives with original filenames in an external directory and run `python3 buffer.py --archives DIRECTORY --check`. The script verifies SHA-256 and reads the archives in memory. Omit `--check` to regenerate tables.
