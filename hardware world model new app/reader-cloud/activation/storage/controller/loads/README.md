# What load does each SRAM output drive?

[Controller pin estimates](ports.csv) · [Geometry and loads](loads.csv) · [Setup sweep](setup.csv) · [Model](loads.py) · [Offline checks](test_loads.py)

**The earlier 50 fF trial misses most outputs once the memories are placed outside the controller.** With two stacks of banks, 1,358 of 1,408 slow-corner estimates exceed 50 fF. The slowest modeled transition is 263 ps. Even at 25% extra routing length and heavier metal capacitance, the recalculated controller has 874 ps of setup slack on the memory path. One-sided placement exceeds the characterized load range on 182 pins.

## Internal loads from the existing layout

[OpenROAD](ports.tcl) reads the repaired split16 database, estimates global-route parasitics and reports minimum and maximum paths starting at every Q input. For each pin the saved value is the largest reported capacitive load across those paths. At slow process the minimum, median, 95th percentile and maximum are **2.06, 23.82, 51.57 and 71.93 fF**. The only three unannotated drivers are unused clock balancing outputs. This run uses existing controller placement and port coordinates. No SRAM was physically routed with it.

## External placement sensitivities

The 300 µm square controller receives 128 bits from each of eleven 567.63 × 58.535 µm macros. Their long pin edges face inward. We rotate the macro coordinates so the bit order runs bottom to top. Even banks lie to the left and odd banks to the right, at increasing distance with 32 µm gaps. A separate test puts every bank on the left. Each estimate pairs the corresponding macro output center from LEF with the actual controller port from DEF. We assume escape to upper metal, with vertical turns in free channels. The memory abstract obstructs lower metals. Pin access, channel capacity, detours around other blocks and manufacturability require actual routing.

| Slow corner | Mean wire µm | Total mean / max fF | Late bound ns | Slew ps | Q setup slack ns |
|---|---:|---:|---:|---:|---:|
| Original timing assumption | — | — | 3.350 | 80 | 1.005 |
| Two sides, Manhattan | 576 | 111.6 / 217.8 | 3.239 | 263 | 1.052 |
| Two sides, 25% longer | 720 | 164.0 / 293.5 | 3.388 | 361 | 0.874 |
| One side, 25% longer | 1,030 | 223.7 / 376.0 | Outside table | — | — |

- Horizontal MET5 contributes 0.13139 fF/µm and vertical MET4 0.19249 fF/µm. Both give 0.914 Ω/µm. These come from sheet resistance divided by width, and area capacitance times width plus both edge terms. The two 25% detour trials use the higher MET3-equivalent capacitance throughout as a stress case.
- The [memory views](../../views.md) supply both read directions at a 150 ps clock transition. Interpolate their upper envelope between 5, 20, 50, 100 and 300 fF. Add the uniform line first moment, resistance times internal load plus half the external wire capacitance in parentheses. Combine the 30–70% output transition and ln(7/3) times that moment in quadrature. The resulting late bound is an engineering estimate. It omits vias, shielding, coupling, repeaters and waveform-dependent effects. One-sided timing columns in the CSV cover only the 1,226 pins inside the load grid.
- The [setup run](risk.tcl) rounds the latest arrival and slowest transition up to whole picoseconds, then applies both to every Q port. The controller uses 20 fF CEB load, [corner-specific enable hold](../limits/README.md) and the 3 ns activation deadline. Summaries include a second test doubling the transition to stress different slew conventions. The worst Q setup then falls to 0.794 ns. Global setup stays at 0.164 ns. These runs check late paths only. Early arrivals, shared clock skew and memory control timing still need a joined layout.
- For independent unbiased data the assumed probability of a rising edge is 0.25. Multiplying by capacitance and voltage squared gives 0.0310 pJ/bit for external wire alone at typical 1.2 V in the two-sided case. Including the internal load gives 0.0402 pJ/bit. At 353 Gb/s and 90% conversion those alternatives are about 12.2 and 15.8 mW of input. Charge only uncovered loads. The two figures overlap, and actual toggles depend on the contents and idle behavior of each bank.

## Reproduce

Run `python3 -B test_loads.py` without the libraries. For a physical replay, use the [controller tools](../run.sh) and the same external 256 × 128 archive as [the earlier pin study](../limits/README.md). Export `PDK`, `OR_BIN` and `SCREEN`, the latter pointing to the repaired split16 directory with its database and original screening constraints. To build that directory separately, run the following from here with absolute paths in the environment.

```sh
here=$(pwd)
work=$(mktemp -d)
(cd "$work" && sh "$here/../group.sh" icg packed 16)
export SCREEN="$work/repaired"
cp ../group.sdc "$SCREEN/screen.sdc"
python3 -B loads.py --archives "$ARCHIVES" --check
```

The script uses fresh temporary directories for all timing runs. Omit `--check` to regenerate the three CSV files. OpenROAD dcf3613, Yosys c12172f and Python 3.12 were used. No vendor views are stored here.
