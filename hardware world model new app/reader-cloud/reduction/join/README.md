# Can a local fold drive the packer?

[Driver insertion](drive.py) · [Loads](bridge.sdc) · [STA](timing.csv) · [Receiver](receiver.csv) · [Power](power.csv) · [VCD counts](activity.csv)

**The original 5 fF fold output fails the 60 and 100 fF load screens.** The [packer](../packer/README.md) presents as much as 59.57 fF before external wiring. At 100 fF, 61 stronger buffers and a new layout bring the slowest source transition down from 1.990 ns to 283 ps. The 55 nm estimate is now **0.256 pJ/MAC above idle for random data and 0.270 for correlated data**. Use this in place of the original [fold](../fold/README.md) term. The packer still needs its own power budget.

## What changed

The original split16 fold and a second implementation with 61 BUFX16H7R drivers ran the same upstream timing window. The new design buffers 60 output bits and valid, then repeats placement, clock-tree synthesis, global routing, slow setup and fast hold repair. Its 19 gate replays passed. Both implementations keep unused sign-extension pins, fault and last at 5 fF. Only 60 bits and valid receive the swept load, including line and sink. Each load uses a new process before estimating parasitics. Area rises from 10,203 to 10,562 µm².

| Output fF | Original SS rule violations | Buffered SS latest ns | Buffered SS max slew ps | TT random mW | TT incremental pJ/MAC |
|---|---:|---:|---:|---:|---:|
| 5 | 0 | 1.436 | 101 | 1.515 | 0.2525 |
| 60 | 122 | 1.501 | 206 | 1.526 | 0.2546 |
| 100 | 122 | 1.543 | 283 | 1.533 | 0.2561 |
| 150 | 122 | 1.596 | 378 | 1.543 | 0.2580 |
| 200 | 122 | 1.648 | 474 | 1.552 | 0.2599 |

At 100 fF, all three source screens pass, with at least 42.6 ps setup and 10.4 ps hold. Across corners, 253–1,543 ps output arrivals and 60–283 ps transitions fit the original 200–2,500 ps packer input window with 50–471 ps transitions. The `inside_packer_window` flag covers this original screen. At 60 fF the fastest FF transition is 39 ps. At 200 fF SS reaches 474 ps. We reran the receiver with 25–600 ps transitions at the same arrival bounds. It passes with worst setup +233 ps and hold +7.4 ps. The broader window covers 60–200 fF at the source port. The very small load and margin at 60 fF leave almost no wiring on the heaviest sink. For example, at 100 fF the remaining 40.43 fF would allow approximately 210 µm of straight MET4 at [0.19249 fF/µm](../hop/leads.csv).

## Power and limitations

TT uses 1.2 V at 25 °C, SS 1.08 V at 125 °C and FF 1.32 V at −40 °C. Each 274-cycle zero-delay replay uses observed clock activity. Active traces represent 128 accepted subtotals, 16 outputs and 8,192 MACs. The buffered implementation has all 9,702 pin activities annotated and seven unused clock-balancing outputs without RC. At 100 fF TT idle, random and correlated powers are 0.2572, 1.5333 and 1.6006 mW. To estimate energy for intermittent folds, pay clocked idle continuously plus 16.391 or 17.255 pJ per accepted subtotal. For the random trace, 428 data transitions plus four valid transitions predict 0.01797 mW extra switching for 95 fF added load. The independent VCD count agrees with the reported difference.

These are separate block layouts with a lumped wire model. Inter-block RC, simultaneous skew, glitch energy, real clock distribution and actual trained-model traffic remain unverified. The result does not establish joined routing or signoff.

## Reproduce

Run `python3 -B check.py` to cross-check the archived data. For all builds use `sh run.sh` with the [packer tools](../packer/README.md), absolute `PDK` and `OR_BIN`. The runner can reuse an existing `FOLD` directory ending in split16/repaired/fix with its VCDs and a `PACKER` directory ending in tree/repaired. Otherwise it generates both in scratch. Retain the scratch directory to rerun `python3 -B collect.py "$SCRATCH"`.
