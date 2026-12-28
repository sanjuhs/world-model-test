# Activation SRAM characterization across corners

[Extractor](views.py) · [24 library summaries](views.csv) · [Public archive links and hashes](../../../reader-optimization/buffer/README.md) · [Selector timing](../physical/README.md)

All three single-port shapes have a tabulated minimum period below 6 ns at every corner. At 256 × 128 the longest period is 3.681 ns at slow process, 1.08 V and 0 °C. The longest default read access time is 3.3032 ns at slow process, 1.08 V and 125 °C. That leaves at most 2.6968 ns of a 6 ns cycle in the latter case to reach a separate staging register, including any selection, routing, clock uncertainty and setup. The existing selector tests assume prefetched data. A direct connection would exceed the tested 0.5 and 1.1 ns input deadlines at that load.

| 256 × 128 corner | Read pJ | Write pJ | Enabled µW | Standby µW | Max read clock to Q ns |
|---|---:|---:|---:|---:|---:|
| TT 1.20 V 25 °C | 12.0293 | 16.2931 | 1.983 | 1.973 | 1.5454 |
| TT 1.20 V 85 °C | 12.1846 | 16.7089 | 17.404 | 17.330 | 1.6034 |
| SS 1.08 V 125 °C | 10.0527 | 13.9599 | 7.774 | 7.754 | 3.3032 |
| FF 1.32 V 125 °C | 15.8024 | 22.2532 | 510.154 | 508.292 | 1.0229 |

In a 48-group array with eleven such macros per group, the enabled leakage estimate rises from 1.05 mW at typical 25 °C to 9.19 mW at typical 85 °C. At fast 125 °C the same array draws 269.36 mW from leakage alone. The tabulated standby state then saves less than 1 mW across the array. Corner selection changes process, voltage and temperature together. The extreme corner is a stress test, with no assigned probability.

## Evidence and reproduction

The [original pinning and TT validation](../../../reader-optimization/buffer/buffer.py) verify each external SHA-256 digest and cross-check LEF area. The new extractor reads the same three archives in memory. It checks all eight named supply and temperature combinations, the units, the default enabled clock events and matching datasheet columns. The tolerance of 0.000551 accommodates rounding a three-decimal datasheet value and a four-decimal Liberty entry, including normalization by the supply voltage. All TT 25 °C quantities from the earlier extract must agree exactly.

- Read and write energies are per enabled access to a whole macro word. Clock rise energy is constant across the five transition entries and clock fall energy is zero. Leakage values are in µW per macro. These figures exclude external wiring, output load switching, control, prefetch and supply conversion.
- The two period fields take the larger of both minimum-period tables over all five slew points. The clock-to-Q column takes the largest read delay across all Q pins and both output directions in default mode. Each table spans 8, 50, 100, 200 and 400 ps of clock slew and 5, 20, 50, 100 and 300 fF of output load. These maxima screen the memory itself. Joint timing still needs address and enable setup and hold, actual loads and downstream timing.
- With the three external archives in one directory, run `python3 -B views.py --archives "$ARCHIVES" --check` from this folder. Omit `--check` to regenerate the CSV. No vendor files are extracted into the project.
