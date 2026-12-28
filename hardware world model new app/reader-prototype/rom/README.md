# A 16 KiB source for one eight-lane reader

[Prototype](../README.md) · [Frame schedule](../digital/README_rtl.md) · [Bench plan](../bench.md)

**At 5.3125 Gb/s one 55 nm ROM macro would consume about 0.6804 mW in the typical 25 °C model.** The eight supplied process, voltage and temperature corners span 0.6304 to 1.2096 mW. This is a library estimate of internal read energy plus enabled leakage for a single small ROM. There is no measured silicon or memory integration in the reader RTL.

## Device and source

The [public release catalog](https://github.com/openecos-projects/ics55_ecos_rom/releases) had no 1,024 × 64 instance when checked. The [pinned ECOS Factory release](https://github.com/openecos-projects/ics55_ecos_rom/releases/tag/rom-v1-55ddd6056b60518fb0f32e653f256c60e1a10360cf74d2801c1e50217a20ccb5) provides a 2,048 × 64 single-port synchronous via ROM. It supplies one complete reader word per access. Its LEF footprint is 291.240 × 84.265 µm, or **0.0245413 mm²**, matching the Liberty area. This excludes surrounding circuitry and routing.

The [upstream documentation](https://github.com/openecos-projects/ics55_ecos_rom) describes an all-zero simulation image. Final contents require a corresponding layout. The release references ICS55 PDK and IP terms. Public download does not establish an open-source license for the macro. This folder contains only the analysis code and compact numerical results.

## Read model

One frame slot lasts 10 ns. At target occupancy the ROM sees 100 million slots/s × 425/512 = **83.0078125 million reads/s**. Assume one enabled clock event per occupied slot, suppressed clock edges for skipped slots and enabled leakage continuously. Count all 64 bits, including scale metadata. No speculative reads or retries are modeled.

| Condition at 5.3125 Gb/s | Internal pJ/read | Enabled leakage µW | Total mW | Total pJ/bit |
| --- | ---: | ---: | ---: | ---: |
| Slow, 1.08 V, −40 °C | 7.594 | 0.012 | 0.6304 | 0.1187 |
| Typical, 1.2 V, 25 °C | 8.179 | 1.418 | 0.6804 | 0.1281 |
| Typical, 1.2 V, 85 °C | 8.266 | 15.476 | 0.7016 | 0.1321 |
| Fast, 1.32 V, 125 °C | 9.936 | 384.789 | 1.2096 | 0.2277 |

[All corners](corners.csv) · [Three traffic rates per corner](rates.csv)

At the hot fast corner, leakage accounts for 31.8% of the modeled total. At typical 25 °C it accounts for 0.21%. Standby leakage is shown separately for a deselected macro with stable inputs. The largest minimum read cycle across corners is 5.1919 ns. Consecutive occupied slots are 10 ns apart, even though the average interval is longer. This screens the cycle constraint only. A real implementation needs early address issue, buffering, clock enable logic and setup and hold checks. Driving this ROM directly on every 1 GHz serial clock would violate its cycle constraint.

The script reads the default enabled CLK power arc (`MARE=0`, `CEB=0`). Its rising and falling entries sum to 8.17944 pJ per event at typical 25 °C. The tables are constant over the five slew points and falling energy is zero. The datasheet’s rounded read coefficient gives 6.816 µA/MHz × 1.2 V = 8.1792 pJ per cycle, consistent with Liberty. Its generic activity note mentions a read/write split despite the read-only device and assumes 50% pin activity. Use the explicit enabled event as a proxy. The sources do not establish energy for particular weights, addresses or output loads.

Multiply pJ/read by million reads/s to get µW, add enabled leakage once, then divide mW by Gb/s to obtain pJ/bit. Clock distribution, address generation, output routing, buffering, serialization and connector costs remain separate. Replace any existing ROM read term at the same boundary before using this estimate. A matched local reference that already reads the same ROM pays this cost too. **Do not extrapolate these numbers to an entire model disc.**

## Reproduce

Use Python 3 and the standard library in this directory.

```sh
python3 rom.py --check
```

This checks all 24 rate calculations against the saved results. Omit `--check` to regenerate the rate table. To independently verify the inputs, obtain the pinned release asset under the applicable terms and pass its local path to [rom.py](rom.py).

```sh
python3 rom.py --archive ics55_ecos_rom_2048x64_m8_b1.tar.gz --check
```

The script verifies the release SHA-256, reads the archive in memory, checks LEF dimensions against Liberty, and checks the enabled energy, both leakage states and minimum period against rounded datasheet values for all eight corners. Omitting `--check` with the archive regenerates both CSVs. No third-party files are copied into the analysis.
