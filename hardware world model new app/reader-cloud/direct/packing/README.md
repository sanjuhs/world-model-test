# A 24-word packer for one-position decode

[Layout](layout.sh) · [RTL](packer.v) · [Power](power.csv) · [Issue periods](periods.csv) · [Timing](timing.csv) · [Receiver windows](window.csv) · [Wire estimates](wiring.csv)

At 6 ns per cycle the typical 55 nm estimate at 100 fF is **0.19057 mW of powered idle plus 229.90 pJ per random block**. Charge this once for each group with three live folds per 24 × 512 chunk. The [nine-fold design](../../reduction/packer/README.md) used 0.5263 mW and 864.53 pJ per 72-word block. Each design has its own layout, control and data width.

## Schedule

Three [60-bit fold outputs](../../reduction/join/README.md) have eight valid rows each. Lane index selects the stripe and the position is fixed. The first valid edge on each lane ranges from S to S+2 relative to the shared start. The 24-entry bank collects signed results in lane × 8 + row order. After waiting W cycles it registers 65-bit sign-extended results on edges S+10+W through S+33+W. The [hop](../../reduction/hop/README.md) captures on S+11+W through S+34+W. W must fit 0 through min(114, period − 34). Boundary tests include missing and extra words, overrun, invalid waits, extreme signed data and reordered arrival. No backpressure or automatic retry exists. The scheduler suppresses dummy outputs, supplies tags and aligns the consumer. A terminal uses its hop's registered output as the boundary. Terminal routing, arbitration, output memory and consumers still need implementation.

| Period in cycles | TT random mW | Typical incremental pJ at W=0 | Largest W tested | Incremental pJ at largest W |
|---:|---:|---:|---:|---:|
| 138 | 0.4682 | 229.90 | 104 | 234.83 |
| 150 | 0.4460 | 229.90 | 114 | 235.33 |
| 160 | 0.4300 | 229.90 | 114 | 235.33 |
| 196 | 0.3861 | 229.90 | 114 | 235.33 |

The [gate traces](activity.csv) span four blocks after warmup. Incremental pJ = (active − quiet mW) × 6 ns × period. For period 196, aligned random data costs 225.48 pJ, skewed sign-extended 16-bit inputs cost 229.59 pJ and all zero valid data costs 81.49 pJ. All 11,756 pin activities were annotated. Six root gates serve 96 write gates and four output gates operate independently. Propagated clocks are used for timing, then a virtual clock permits VCD-driven gating activity. Zero-delay VCD omits dynamic hazards.

## Wiring and timing

14,843 µm² of cells fit a 225 µm square global route. TT, SS and FF use 1.20 V at 25 °C, 1.08 V at 125 °C and 1.32 V at −40 °C. At 100 fF and a 2.5 ns output budget the worst setup and hold are +1.078 ns SS and +13.74 ps FF. Individual blocks pass 0.20–2.50 ns arrival with 50–600 ps transition. The primary power sweep uses 0.20–1.50 ns inputs, 50–200 ps transition and 50/20 ps setup/hold uncertainty. Seven missing RC drivers are dummy clock outputs.

Using [peak sink loads](sinks.csv) leaves room in the 100 fF budget for at most 373 µm of MET4 from the fold and 375 µm to the hop, or 546 and 549 µm on MET5. Applying the [uniform-wire model](../../reduction/hop/leads.py) gives worst arrivals of 1.575 and 1.404 ns on MET5. No extra energy is charged for these wires because the budget already includes them. Bends, coupling, vias, floorplan, joint clock skew and extracted timing remain unverified. Short wires can require fresh minimum-delay checks.

## Reproduce

Run `sh verify.sh` for the RTL and archived checks. [derive.py](derive.py) regenerates the RTL and testbench from the nine-fold tree. A complete rebuild with `sh run.sh` uses the [same pinned PDK](../../../reader-prototype/digital/README.md), Python 3.10+, Icarus 13, Yosys c12172f and OpenROAD dcf3613. Provide absolute `PDK` and `OR_BIN`. Optionally set `HOP` to the 65-bit split hop's repaired directory. Logs and vendor files stay outside the checkout.
