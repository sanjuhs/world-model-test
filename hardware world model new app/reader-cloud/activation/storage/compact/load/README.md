# One-bank activation wiring

[Controller timing](../TIMING.md) · [Input capacitance](ports.csv) · [Nine cases](loads.csv) · [Generator](single.py)

The revised 196 µm controller presents an average **5.90 fF per Q input at typical process** before adding the SRAM wires. A centered macro to the left raises the estimated total to 55.83 fF per bit. At 1.2 V, independent unbiased bits would spend 0.02010 pJ/bit charging that total, including 0.01798 pJ/bit for the external wires alone. These two quantities overlap. Use only the incremental portion outside any existing memory and controller allowance.

| Placement | Typical mean length µm | Typical mean total fF | Slow maximum arrival ns | Slow maximum slew ps |
|---|---:|---:|---:|---:|
| Left | 305 | 55.83 | 3.013 | 114 |
| Right | 277 | 52.18 | 3.013 | 114 |
| Left, 25% detour | 381 | 79.31 | 3.061 | 149 |

The first two cases put the SRAM long edge 32 µm away from the corresponding controller edge. All 128 bit positions use their individual pin coordinates. The model follows the [eleven-bank comparison](../../controller/loads/README.md) for geometry, metal coefficients, CLK-to-Q interpolation and line delay. The extra distance case uses the higher MET3 capacitance for both axes. The memory is external to the controller placement. This is a length sensitivity estimate with no actual memory routing, via or coupling extraction.

All nine load ranges fall within the 5–300 fF read tables. The slow detour fits the 3.35 ns and 250 ps input screen before allowing extra skew. A shared floorplan must establish which placement works, including write paths, address, enable, and control loading from all memory ports.

Set `SCREEN` to the absolute path of the revised `repaired/early` layout from the [timing run](../TIMING.md). Export `OR_BIN`, `PDK` and the external archive directory `ARCHIVES`. Run `python3 -B single.py --archives "$ARCHIVES" --check` here to replay all three corners in temporary directories. Omit `--check` to refresh both CSV files.
