# A single-position activation controller

[Driven power](driven_power.csv) · [Driven timing](driven_timing.csv) · [SRAM interface checks](pins.csv) · [Full descriptors](finite.csv) · [RTL](reader.v) · [Direct schedule](../route/README.md)

**The one-bank controller consumed an estimated 17.86 pJ per 128-bit read above 0.186 mW of clocked idle at typical 55 nm conditions.** Four banks cost 18.48 pJ above 0.198 mW. These are placed, globally routed standard-cell estimates. The SRAM macro, its Q launch, the incoming write data bus and global distribution require additional energy.

| 256 × 128 banks per group | Area excluding SRAM, µm² | Quiet mW | Highest read increment, pJ | Highest selected write control, pJ | Q rises / read, maximum |
|---|---:|---:|---:|---:|---:|
| 1 | 5,372 | 0.18646 | 17.8615 | 0.09985 | 31.639 |
| 2 | 5,921 | 0.19140 | 17.1381 | 0.21816 | 31.897 |
| 4 | 6,663 | 0.19757 | 18.4790 | 0.22923 | 32.096 |

This table uses the driven TT 1.20 V, 25 °C design. Add quiet power over the entire clocked interval, then multiply read and write counts by the respective increments. Use `increment_pJ` per operation, computed as (total mW − quiet mW) × 6 ns × metered cycles / operation count. The read figure includes address logic, the two-word queue, history, control and the assumed output loads. The write figure covers local control commands and external address pin drive. Apply the [SRAM event prices](../../activation/storage/views.csv) separately. Also charge SRAM static power, clock pins and output movement once. At 1.2 V the incremental Q launch energy in pJ is rises × load in fF × 1.44 / 1,000. The synchronous test memory holds Q through writes. A write-through macro can incur additional launch activity.

## Data path and coverage

The [three-position controller](../../activation/storage/issued/README.md) delivered 96 bits per activation step. A single position needs 32 bits. A new two-entry queue takes 128-bit returns and serves four beats per word. Three striped consumers share the current 32-bit value or the previous one if they lag by one step. Two-stage occupancy tracking counts outstanding reads before reserving another slot. The three read consumers drive no combinational SRAM enable path.

Each input column occupies 32 words, stored in local visitation order. One group in 8B with eight groups requires at most seven slots. The 14B case with fourteen groups requires 27. The controller accepts 14-bit lengths because the synthetic 8B output head needs 10,383 trios. The distributor must issue the selected local fill addresses, hold unselected addresses quiet, and assert start on the final fill edge. It supplies write data directly to the SRAM. The done signal means the last command issued. Consumers must still drain before reconfiguration.

[Full-length RTL tests](finite.py) checked 7,214,592 consumer vectors across one group and one occurrence of each projection in both designs, with no repetition multiplier. Counts scaled by layers and groups match the schedule. [Gate tests](tb.sv) use 35 trios, meter 27 in the middle and verify 864 read events per window. `repeat` revisits one column, `cycle` visits 7, 14 or 27 slots and `burst` does the same at period 138 instead of 196. [Stimuli](stimulus.py) come from the integrated fixed-reader take patterns across all three launch phases. Gate power uses phase 2. The `write` window fills uninterrupted. The `sparse` window alternates 32 writes and 32 idle cycles. Both omit the descriptor launch. The maximum observed increments are workload estimates. Actual per-projection setup and draining can differ.

OpenROAD uses a virtual clock after STA to retain gated-clock activity. All pins were annotated. Each read window toggled the 288 gated register sinks 221,184 times in aggregate. The one-bank VCD pin spelling is normalized from `ceb` to `ceb[0]` without changing values or times.

## Timing envelope

[Plain power](power.csv) and [plain timing](timing.csv) preserve the first pass. Its two-bank slow-corner CEB slew of 566 ps exceeded the 400 ps SRAM table. The driven version explicitly buffers all CEB, address and GWEB pins. Its nine base screens pass with at least 1.070 ns setup rounded to three decimals and 34 ps hold. The 6 ns budget assumes latest Q and take arrivals of 3.40 and 4.10 ns, a 3.90 ns activation delivery deadline and 20 fF CEB loads. Address and GWEB loads are 20 fF for one bank and 80 fF for two or four. Clock uncertainty is 50 ps setup and 20 ps hold.

A deliberately uniform 500 ps control hold constraint fails six of nine driven runs, by as much as 224 ps. The base screen sets 250, 500 and 190 ps at typical, slow and fast corners, respectively. [The independent macro check](pins.py) recomputes actual per-pin hold and setup limits for 50–150 ps memory clock slew and data/control slew table knots up to the next knot above each observed pin slew. All 27 driven checks have positive modeled margin. Cell and SRAM slew conventions can differ. Wire delay, actual clock skew, write-data timing and joint placement are still unverified. The 180 ps transition objective during repair is stricter than the final library rules and is not met on every internal node. The reported STA pass uses the library rules and listed external assumptions.

## Reproduce

Follow the [ICsprout55 setup](../../digital/README.md). Set `PDK` and `OR_BIN` to absolute paths and `ARCHIVES` to a local directory containing the [pinned SRAM archive](../../activation/storage/views.md). Run `sh run.sh` here with Python 3.12, Icarus Verilog 13, Yosys 0.68+post c12172f and OpenROAD dcf3613. The rebuild uses temporary storage and compares the saved CSVs. With no `ARCHIVES` it skips recomputing the independent pin table. Add `--save` to update outputs. Run `python3 -B test_activation.py` to check the published accounting and timing without external tools.
