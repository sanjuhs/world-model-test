# Engine timing at the activation interface

[Engine](../../../stream/README.md) · [STA](window.tcl) · [Runner](run.py) · [18 results](window.csv)

At 166.67 MHz the retimed 55 nm engine accepts a 100–1,500 ps arrival window on all 32 activation inputs at 50, 100 and 200 ps slew in three separate corner checks. The smallest input setup slack was 3.976 ns. The minimum hold slack was just **11.138 ps** at slow/hot and 50 ps slew. Letting the input change at 50 ps instead of 100 ps failed hold in three of nine tests. At 50 ps slew the slow and typical margins were −38.862 and −9.540 ps.

The return signal `x_take` arrived between 0.448 and 3.249 ns across corners with a 5 fF port load. Its slew on the late slow-corner path reached 120.532 ps. The two slew columns describe the paths with earliest and latest arrival. The load columns give the range of effective capacitance reported at engine inputs including internal routing. Those values span 2.030–6.125 fF before wiring to the feeder.

The engine uses a 6 ns period, propagated clocks, 50/20 ps setup/hold uncertainty, and a 100–1,500 ps RX window. The sweep changes only the activation port constraints. Setup and hold columns without an x prefix cover the whole engine. All rows use global route parasitics. The feeder, engine and memory need a common layout to verify actual input slew, clock skew and interface delay.

## Reproduce

Use the external 55 nm library cache and OpenROAD dcf3613 from the [stream run](../../../stream/run.sh). Set `PDK` to its absolute cache path and `OR_BIN` to the executable if outside PATH. Set `THIRD` to the absolute path of the `pipeline/repaired/third` directory in the temporary build tree printed by that run. It must contain the repaired engine database and the 6 ns constraints. Run `python3 -B run.py` here. It reads that database without modifying it, checks that each bound covers 32 inputs, verifies the negative control and rewrites [window.csv](window.csv).
