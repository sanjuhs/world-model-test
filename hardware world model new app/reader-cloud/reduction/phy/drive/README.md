# Driving 131 bridge inputs from the fixed-frame receiver

[Baseline](../README.md) · [All timing attempts](timing.csv) · [Pin groups](ports.csv) · [Power](power.csv) · [Replay counts](activity.csv)

**The original 5 fF RX fails when the load reaches 50 fF.** With stronger output registers, dedicated core buffers and a revised clock tree, the fastest candidate satisfying all timing screens delivers 128 data bits, valid, start and error within 913 ps at 100 fF per signal. This is an isolated endpoint estimate. It leaves just 7 ps for additional delay against a 920 ps target.

## What changed

The [sizing pass](size.py) keeps the XOR and framing logic on the register side of each new buffer. It upgrades the 131 corresponding registers to DFFQX3H7R and inserts BUFX8, BUFX12 or BUFX16 drivers. Commit remains local at 5 fF. The trials retain the same frame format, four phase capture and one registered beat per 2 ns. All loads include expected downstream inputs and wire. The 50 and 100 fF screens each start with a fresh OpenROAD process.

| Build at SS | Max arrival at 50 / 100 fF, ps | 100 fF max slew, ps | Limitation |
|---|---:|---:|---|
| Original RX89 | 1,337 / 1,806 | 2,134 | Setup, pin slew and capacitance |
| b8 | 1,014 / 1,120 | 474 | Misses 1,050 ps at 100 fF |
| b12 | 978 / 1,049 | 318 | 1.5 ps setup slack at 100 fF |
| b16 | 985 / 1,038 | 243 | Misses preferred 920 ps |
| f16-102-24 | 860 / 913 | 243 | Early input hold misses by 13.4 ps |
| **hf16-102-24** | **860 / 913** | **243** | 7.2 ps to preferred 920 ps |

The first three buffered trials use a 102 µm square. In the f-series the numbers identify buffer size, side length in µm and clock sink cluster setting. These tests use BUFX12/16 clock drivers, a BUFX16 root and target 920 ps during repair. The h-prefix adds [another slow-corner repair](hold.sh) with a widened input window. This fixed early hold without adding a pipeline cycle. All rows are compared at a 1,050 ps source deadline, including 50 ps setup uncertainty separately. The `fits_920ps` column applies the tighter limit to the 131 output arrival times after the common timing and input guard checks.

The selected 3,616 µm² implementation passes at TT, SS and FF. Its narrowest nominal setup/hold margins are +52.7/+24.7 ps at the common deadline. The [phase sweep](../timing.tcl) tests 270 ps earliest, 335–430 ps latest and 5–50 ps input transitions for phase zero, with 500 ps offsets for later phases. The worst input path has +23.9 ps slack. Across corners the 50 fF output arrivals span 240–860 ps, with 34–148 ps transitions. The 100 fF outputs span 256–913 ps with 59–243 ps transitions. Propagated clocks cover the internal tree. A routed bridge connection can add distributed RC delay, coupling and clock skew.

## Power at the typical corner

These are **RX-only** estimates in mW for `build=hf16-102-24` at 1.2 V, 25 °C. Replace the baseline RX charge and retain the [TX73](../power.csv) cost once. The 131 output loads are included. Do not add another line energy for those same capacitances.

| Stimulus | 50 fF | 100 fF |
|---|---:|---:|
| Clocked idle | 2.380 | 2.380 |
| Random, 138 clocks/frame | 5.550 | 6.700 |
| Correlated, 138 clocks/frame | 5.435 | 6.557 |
| Random, 196 clocks/frame | 4.613 | 5.423 |
| Correlated, 196 clocks/frame | 4.532 | 5.323 |

There were 3,171 annotated activity pins, no missing activity and 14 unconnected clock balancing outputs without parasitics. At continuous random load the 105,324 observed bridge transitions in 3,312 ns predict 1.14483 mW more switching for 50 fF extra load. The power report agrees within 4 nW. Each active trace covers 208,896 payload bits and 12 commits after warmup. The power estimate uses zero-delay gate behavior and global-route RC. It excludes the upstream analog interface, downstream bridge logic and glitch energy.

## Reproduce

Run `python3 -B check.py` for archived checks and `sh run.sh` for synthesis, placement, clock trees, global routing, repair and gate replay. Use the [same tools and PDK variables as the baseline](../README.md). The runner builds eleven variants including the unchanged baseline, measures timing at both loads and all three corners, and measures typical power on eight selected variants. Databases and raw VCDs stay in the printed scratch tree. Reprocess them with `python3 -B collect.py "$SCRATCH"`.
