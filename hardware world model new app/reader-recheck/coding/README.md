# What actually switches on the wires?

[Recheck](../README.md) · [Archived payloads](../../experiments/data/slice_payloads.csv) · [Coding sweep](toggles.csv) · [Equal-time cases](paced.csv) · [Decoder](decoder.csv)

**Most of the savings on the correlated trace come from changing the frame format.** In the paced comparison, replacing two header bits per byte with a sync byte per burst removes 0.158 transitions per delivered bit. Gray coding with bitplanes saves another 0.066. Bus inversion saves another 0.022 after including flag transitions. These are transition counts. Electrical energy depends on the actual loads, neighboring lanes, clocks and logic.

## Reproducing the original counts

The first 425 bytes on each of eight lanes carry 27,200 bits. For an observation spanning T unit intervals (UI), the draft activity factor α counts transitions between adjacent samples divided by 8 × (T − 1). DBI totals include changes on a ninth wire, still normalized to eight data lanes. The original burst-labeled activity numbers contain **no sync word**. The byte-header cases include a 0 then 1 before each lane byte.

| Traffic | Byte header α | Unframed α | Gray + planes α | DBI α incl. flag | Gray + planes + DBI α incl. flag |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.550277 | 0.503199 | 0.500846 | 0.424169 | 0.418579 |
| Correlated | 0.423011 | 0.355730 | 0.289239 | 0.315350 | 0.266770 |

For example, correlated unframed Gray + planes + DBI produces 6,725 data changes and 529 flag changes. The α denominator is 27,192. For comparing different amounts of framing, divide by the **27,200 delivered bits** instead. The CSV reports both `all_alpha_per_data_wire` and `changes_per_bit`, plus a periodic count that also closes the final-to-first edge. The ordinary counts omit both the initial launch and return to idle. All counts include both rising and falling transitions. Clock and return conductors are excluded.

## Equal delivered payload and time

Every row below sends 27,200 bits in 5,120 UI at 1 Gbit/s per lane, or 5.3125 Gbit/s for eight lanes. Values are changes per delivered bit, including the DBI flag where applicable.

| Payload | Byte header | A5 bursts | + Gray planes | + DBI | DBI holding ties |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 0.68768 | 0.51904 | 0.51647 | 0.43426 | 0.42213 |
| Correlated | 0.52864 | 0.37088 | 0.30478 | 0.28228 | 0.27757 |
| Correlated with synthetic FP16 scales | 0.53426 | 0.37765 | 0.31640 | 0.28934 | 0.28404 |

* **Byte pacing** distributes 425 active slots over 512 ten-UI slots using a credit counter. Idle slots drive zeros.
* **Burst pacing** sends 0xA5 before each 64-word block. Seven blocks carry 425 useful words, 23 zero pad words and seven sync words. Another 185 idle words are distributed across gaps. Alignment and length are known externally. A sync symbol can also occur in payload, so this calculation cannot establish acquisition, loss detection or resynchronization.
* **No pacing** in [toggles.csv](toggles.csv) isolates framing effects. A full 64-word burst uses 1/65 = 1.5385% of transmitted time for sync. With a known short tail, 425 words need seven sync words (1.6204%). With full final padding they need 455 transmitted words (6.5934% nonpayload). `overhead_pct` counts nonpayload time including any idle, separately from extra wires. Across 1,024 bytes/lane the correlated A5 comparison is 0.35912 raw, 0.30110 Gray planes and 0.27986 combined.
* **Coding** packs bytes low bit first. Gray maps each four-bit pattern to `g = x XOR (x >> 1)`. Plane order across each eight-byte block is low-nibble bit 3, high-nibble bit 3, low bit 2, high bit 2 and so on through bit 0. Short blocks use only actual bytes. Gray alone raises unframed correlated α to 0.41703. Planes alone give 0.39059.
* **DBI** compares each eight-bit time slice with previously transmitted levels, starting from zero. Invert if more than four data wires would change. The `gt4` rule sends ties unchanged. `hold_tie` chooses the prior flag on ties, reducing flag changes. Headers, padding and idle are fixed with flag low. One extra wire per eight data lanes costs 12.5% more data-side contacts, 64 extra at 512 lanes. Storing the flags offline also costs one bit per eight payload bits. Keeping the same contact budget sacrifices payload rate.
* **Metadata** replaces 1/17 of bytes, preserving gross payload size. Each 16 rows of weights contain 256 nibbles and are followed by four 16-bit scales in one row. Scales bypass Gray and plane rearrangement but can use DBI. Sensitivities use positive synthetic binary16 values drawn as two raised to a uniform exponent in [−8, −3], or uniform random metadata bits. Both use seed 3017. Complete-group traces use 425 or 1,020 rows. These are synthetic streams, not trained model tensors.

## Incremental receiver logic

[The word decoder](decode.v) accepts a deserialized word of 32 lanes × 8 bits at 125 MHz. Four disjoint 256-row segments exercise all archived bytes per traffic type. [The testbench](tb.sv) verified 65,536 bits per replay, including independent output-register references for byte and binary-plane layouts. After DBI flag reversal, the Gray inverse XORs each plane with the previous decoded plane of the same nibble parity. The first two planes start each block.

| Decode operation | Correlated incremental mW | Correlated pJ/bit | Random pJ/bit |
| --- | ---: | ---: | ---: |
| DBI only | 0.03867 | 0.00121 | 0.00159 |
| Gray planes | 0.57765 | 0.01805 | 0.02137 |
| Both | 0.63000 | 0.01969 | 0.02391 |

The [flow](word.sh) maps with Yosys, simulates functional gates in Icarus and annotates every pin from VCD in OpenSTA within OpenROAD. Subtract the register bank with matching output activity and divide by 32 Gbit/s of continuous payload. This is **pre-layout** typical 1.2 V, 25 °C, 5 fF output loads and ideal clock distribution. No routed wire capacitance, glitch delays or upstream drive costs are included. The gate replay uses full, aligned blocks and externally supplied block markers. It excludes flags’ physical interfaces, sync detection, metadata bypass and transpose storage to recover byte order. Gray outputs remain in binary bitplanes. Only the software inverse verifies final byte order and partial tails.

## Does the lower toggle count save energy?

[Matched comparison](compare.csv) · [Eight transient runs](spice.csv) · [Circuit and guards](../analog/README.md)

**The simulated data path saved 7.54 fJ/bit, below the separate decoder estimate of 18.05 fJ/bit.** All eight runs passed the guards. Cyclic changes fell by 20.1% and data-path energy by 9.7%. On lanes 6–7, coding actually increased the count from 66 to 70 and added 1.40 fJ/bit. The TX output rail is included in each path total.

| Encoding | Changes per 1,024 bits | TX output fJ/bit | Data path fJ/bit | Incremental decode fJ/bit | Conditional sum fJ/bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 348 | 14.872 | 77.463 | 0 | 77.463 |
| Gray planes | 278 | 11.974 | 69.919 | 18.052 | 87.970 |

The [replay](spice.py) takes the first 16 correlated bytes per lane. Each run drives two adjacent wires, pairing 0–1, 2–3, 4–5 and 6–7 independently. The raw and Gray-plane streams each carry four × 256 = 1,024 useful bits. Both use the same [two-wire model](../analog/link.py) with a DDR serializer, 2 Gbit/s per wire, 0.30 V swing, 0.8 pF per wire, 0.04 pF mutual capacitance, 10 fF receiver output load and 1.2 V core. Select advances by 100 ps and the parallel pair arrives 50 ps after select. Simulations use TT at 27 °C and a maximum 4 ps timestep.

Each 128-UI period includes the wraparound edge after a 12-UI warmup. The energy integral covers TX core and output rails, mux, RX core, local clock buffers and ideal reference work. It excludes upstream ideal drives and the inter-chip forwarded clock. The comparison requires zero wrong bits, at least 25 mV pad margin and held outputs ≤0.30 V or ≥0.90 V throughout the sampled guard window. The model's negative Dvt0 warning is retained. No sync, idle, scales or DBI are present. Pairs have no cross-pair coupling.

The decoder estimate uses all 65,536 correlated bits and has a 1 Gbit/s per-lane rate. Using its energy per bit at 2 Gbit/s assumes parallel decoding or retiming, without costing the extra buffering. This comparison identifies a break-even target for the active coding logic. A system estimate would also need realistic metadata, framing, layout and receiver timing.

## Reproduce

Run from this directory. Python 3.10+ suffices for the coding sweep, comparison and tests on saved results. The gate flow uses the [pinned reader PDK fetcher](../../reader-prototype/digital/fetch_pdk.py) and the same toolchain as the [reader implementation](../../reader-prototype/digital/README.md). Set `READER_PDK` to an external cache and `OR_BIN` to OpenROAD if needed. The transient rerun needs [NumPy, curl and ngspice 47](../analog/README.md#reproduce).

```sh
python3 -B coding.py
./word.sh
python3 -B spice.py
python3 -B compare.py
python3 -B -m unittest test_coding -v
```

The [software simulation](coding.py) checks byte equality on every round trip before emitting the row. The gate flow leaves PDK files, waveforms and netlists outside the repository.
