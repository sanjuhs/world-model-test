# Timing at the 256 × 128 memory boundary

[Extractor](limits.py) · [144 combinations](limits.csv) · [Macro characterization](../../views.md) · [Controller](../feeder.v)

At the slow 125 °C corner the active-low bank enable must be stable for up to **804.05 ps before and 418.05 ps after** the rising memory clock. These are pin requirements. Controller output timing also has to allow for the path to memory and differences in clock arrival. The issue flag permits an external address sequencer to advance. Every address bit must satisfy the address constraints independently.

| Corner | CEB setup / hold ps | Address setup / hold ps | Read clock to Q ns | Q slew ps |
|---|---:|---:|---:|---:|
| Typical 1.20 V, 25 °C | 387.45 / 215.375 | 219 / 216.05 | 1.2671–1.35195 | 22–39.4 |
| Slow 1.08 V, 125 °C | 804.05 / 418.05 | 454.7 / 408.4 | 2.7568–2.9414 | 44.7–70.7 |
| Fast 1.32 V, −40 °C | 235.45 / 137.05 | 138.55 / 138.45 | 0.7142–0.7556 | 13.7–26 |

The three rows bound the selected slew and load range separately at each corner. A slow-corner CEB pin contributes 8.4 fF before external wiring. An address shared by eleven macros contributes up to 89.1 fF per bit. A write interface also needs up to 800.3 ps of data hold and 842.25 ps of write-mask hold in this range.

Read propagation uses 50% crossings. The separate datasheet output hold value at fast −40 °C is only 556 ps. It is a scalar reference with no load sweep here. Test early arrivals separately and check for adverse skew before using propagation delay as a hold bound. At loads above 50 fF or input transitions outside 50–150 ps, recompute the pin limits.

## Reproduction

Run `python3 -B limits.py --archives "$ARCHIVES" --check` here with the same external 256 × 128 archive as the [parent study](../../views.py). Omit `--check` to refresh the table. The script verifies the pinned SHA-256 digest, reuses the original area, unit and datasheet checks, and cross-checks the first CEB and address constraints against the matching scalar specification.

Each of eight corners has three independent clock and pin slew choices (50, 100 and 150 ps) and two Q loads (20 and 50 fF). Liberty uses 30–70% transitions. The 150 ps point is halfway between 100 and 200 ps. Interpolate both axes before taking the worst direction or pin. Setup and hold use the pin slew as the first index and clock slew as the second. Read access and transition use clock slew and load. The CSV covers both CEB modes, enabled address and write controls, all 128 enabled write inputs and both directions on all 128 default read outputs. These are numerical library lookups without a physical bank placement or coupled wiring.

## How late can the selector deliver an activation?

[Controller interface sweep](engine.csv) · [STA](engine.tcl) · [Reproduction](engine.py) · [Earlier 1.5 ns check](../../../physical/engine/README.md)

The existing 6 ns repaired arithmetic engine passes both 3.0 and 3.9 ns latest arrival at all 32 activation inputs. The 30 checks span three corners and 25, 50, 100, 200 and 300 ps input slew. Each keeps a 100 ps minimum delay. The smallest activation setup margin falls from 2.449 ns at 3.0 ns to 1.549 ns at 3.9 ns. The smallest overall setup margin stays at 0.559 ns. The slow-corner **hold margin drops to 1.24 ps** at 25 ps slew. Check the earliest paths with actual shared clocks and routing before accepting that interface.

The engine request `x_take` arrived between 0.448 and 3.249 ns. Slew on the early and late paths spanned 35.3–120.5 ps with the same 5 fF load. Its combinational logic does not consume the activation bits. The script checks all request arrivals and slews against the earlier test. It also checks the expected 900 ps change in activation setup with unchanged hold, overall timing and library pin limits.

Follow the [original engine instructions](../../../physical/engine/README.md) to set `THIRD`, `PDK` and `OR_BIN`. Run `python3 -B engine.py --check` here using those external files. Omit `--check` to update only the new CSV. The script leaves the engine layout and earlier sweep untouched.

## Wider slew checks

[Read enable limits](enable.csv) · [Additional engine runs](wide.csv) · [Reproduction](wide.py)

The original 144 memory cases remain unchanged. The expanded read-only CEB check evaluates 8, 50, 100, 150, 200, 300 and 400 ps transitions against 50, 100 and 150 ps clock slew. This includes every table knot in the specified interval. Piecewise bilinear interpolation reaches its extrema at the corners of each rectangle. The CSV combines both CEB transitions and gives additional interpolated maxima at 229 ps of CEB slew. The 229 ps value is a sensitivity at the SRAM pin. The standard-cell and memory views specify different slew derating factors, 0.5 and 1 respectively. Check the actual pin waveform and timing-tool convention before translating controller output slew into an exact SRAM constraint.

| Memory corner | Read setup range ps | Read hold range ps | Setup / hold maxima at 229 ps |
|---|---:|---:|---:|
| Typical 25 °C | 336.4–438.7 | 177.1–245.45 | 405.70 / 224.12 ps |
| Slow 125 °C | 733.3–877.1 | 351.2–451.5 | 831.02 / 426.62 ps |
| Fast −40 °C | 195.8–284.8 | 104.1–186.7 | 252.05 / 152.50 ps |

Over all eight memory corners, setup spans 195.8–877.1 ps and hold spans 104.1–451.5 ps. A uniform 420 ps hold constraint is 31.5 ps short at the upper end of the slow range and 174.55 ps stricter than the typical 25 °C maximum. These differences precede interconnect and clock margins. Transitions exceeding the 400 ps SRAM input limit are outside this check.

The engine receives activation data through a different cell. Its input delay table spans 12.1961–795.659 ps. Both 400 and 500 ps input slew are within that table. The extra twelve STA cases pass the original 3.0 and 3.9 ns deadlines. At 3.9 ns the worst activation setup margin is 1.522272 ns at 400 ps slew and 1.502907 ns at 500 ps. The minimum activation hold margin in the new runs is 69.136 ps. The earlier 25 ps slew test remains the tightest hold case. These isolated runs exclude the interconnect to the joined selector.

With both sets of environment variables above, run `python3 -B wide.py --archives "$ARCHIVES" --check`. To reproduce only memory bounds, append `--memory-only`. The script cross-checks the original CEB points, all 32 activation input paths at both bounds, and the independent return-path results. Omitting `--check` writes only the new tables.
