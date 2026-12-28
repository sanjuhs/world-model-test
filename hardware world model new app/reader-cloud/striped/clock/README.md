# Clock fanout to 32 distributed serializers

[Selected costs](choice.csv) · [Lowest mismatch](low_skew.csv) · [Clock and local gear](gear_boundary.csv) · [Sweep](clock.csv) · [Candidates](candidates.csv)

**A 500 MHz, 1.2 V clock feeding 32 distributed gearboxes costs an estimated 12.93 mW per 192-site group.** Of this, 10.69 mW charges clock wires. A 56-group device adds 0.724 W on its internal rails or 0.805 W at 90% conversion while all group roots run. The estimate is an independent routing sensitivity using a selected geometry and 55 nm timing and power libraries. Real clock distribution may use different topology, voltage or local generation.

## Typical rail mW per group

| ROM sites per stripe | Short | Nominal | Long | Nominal wire only | Nominal with active gear | Nominal with clocked idle gear |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 7.13 | 9.67 | 11.52 | 8.13 | 19.12 | 13.35 |
| 192 | 8.60 | 12.93 | 15.08 | 10.69 | 22.39 | 16.62 |
| 256 | 9.69 | 13.10 | 15.82 | 11.39 | 22.55 | 16.78 |
| 1,024 | 18.44 | 25.49 | 30.58 | 22.79 | 34.95 | 29.18 |

- The three columns of tree power are alternatives. Wire power is a subset. The final two columns add the 32 [g15 lane estimates](../gear/power.csv) once, using random P138 or quiet at 5 fF per serializer output. These add 9.455 or 3.683 mW respectively. For integration with a model that already includes gear, add **only** `total_mW` from [choice.csv](choice.csv) for each running root. The tree has one rise and one fall every 2 ns, independent of weight values and valid slots. `pJ_raw_bit` divides by 64 Gb/s and applies only under continuous full-rate traffic.
- Local clock gating inside g15 leaves this tree running. With verified upstream gating, charge full tree power for its enabled duration and `leakage_mW` for the remaining duration. Include enable distribution, gate insertion, warmup and safe-stop windows separately. Leakage is already included in the running total.
- The tree ends at the [gearbox input](../gear/README.md). The clock-port net and first clock-buffer input capacitance must be driven externally. OpenSTA's local cell power covers internal gate work and output loading. This assessment omits the forwarded strobe, off-chip clock recovery, four-phase generation, [analog switches and their local clocks](../link/README.md), address and ROM timing trees, gating control and the source oscillator. Keep separate allowances for them and remove any overlapping upstream distribution fee.

## Circuit and geometry

One [site](../paths/README.md) occupies 165.13 µm square at assumed 90% ROM density. Each stripe covers an 8 × 16, 12 × 16, 16 × 16 or 32 × 32 array. Place 32 serializer inputs at stripe centers on a regular grid. For rectangular patches, use eight rows by four columns. For square patches, use four rows by eight columns. This gives the lower-capacitance horizontal layer the extra split on square patches. Each group has its own centered source and never crosses another group.

The balanced tree alternates axes for five binary splits. Along the eight-way axis the displacements are 2, 1 and 0.5 patch pitches. Along the other axis they are 1 and 0.5. Total nominal length, counting each branch once, is 28 pitches along the first axis plus 12 along the other and a 1 µm root stub. The **short** sensitivity moves each final serializer toward a shared edge and replaces 0.5 with 0.1 pitch. This would also change the 64-bit data wiring. No reduction in overall device energy follows without rerouting that bus. The **long** sensitivity lengthens all branches 20%. Each case independently reselects segments and drive.

[The OpenROAD calculation](tree.py) uses the [hash-pinned H7CR and nominal MET4/MET5 data](../../distribution/README.md), 0.19249 and 0.13139 fF/µm respectively, both 0.914 Ω/µm. It solves a representative leg with a BUFX8 root, even pairs of matched inverters on each branch and a BUFX16 terminal. Each π section includes the next sink, adding the other head cell's pin capacitance at each fork. Cell power is multiplied by branch multiplicity from 1 to 32. The source also charges the root input. Explicitly specifying activity 2 per 2 ns period yields C × V² × 500 MHz. Summed switching must match this calculation within 0.3%. Three corner samples use the same nominal metal coefficients and TT 1.2 V 25 °C, SS 1.08 V 125 °C or FF 1.32 V −40 °C cell data.

The [clock pin extraction](pin.tcl) reads propagated clock reports from the existing g15 global-route database. Load ranges are [8.532–8.906 fF TT, 8.308–8.716 fF SS and 8.786–9.111 fF FF](leaf.csv). Use the largest in each case. Thirty-two TT loads account for 0.205 mW of the total. Each clock source has a 50 ps input transition.

## Timing limits

The nominal 192-site choice uses 189 cells and 87.19 mm of total metal. Rising insertion delays are 2.874 ns TT and 5.155 ns SS. Insertion beyond one period can support continuous clocks if launch phases, startup and gating are designed for that latency. It is unsafe to assume all lanes, upstream ROM commands and forwarded phases are already aligned.

The `valid` screen requires output loads within the cell limits, all transitions at most 795.659 ps, terminal slew at most 50 ps consistent with the local gear constraint, and a chosen minimum high and low interval of 0.70 ns at each cell. The interval uses the rise/fall delay difference from a nominal 1 ns half-cycle, a linear timing approximation. It also checks these conditions with the same cells on a 2% longer leg. The symmetric ideal model gives zero inter-leg skew. The `skew_ps` sensitivity takes the larger rise or fall shift between nominal and perturbed legs at any cell corner. It is a deterministic perturbation, with no statistical yield or physical phase guarantee.

The lowest-power nominal rows show 103, 90, 144 and 537 ps shift respectively, significant against the 500 ps serial bit interval. For 1,024 sites, [selecting for lower mismatch](low_skew.csv) reduces the shift to 198 ps for 26.71 mW per group. The independent serializer and channel simulations have not been closed against these shifted clocks. Verification needs physical routing, variation and coupling extraction, jitter, pulse distortion, relative phase control, supply analysis and deskew.

## Reproduce

Run `python3 -B choose.py` then `python3 -B verify.py` to regenerate selections and check the 546 samples offline. To refresh the raw table with cached libraries, set `PDK` and `OR_BIN` as in [the ROM path study](../paths/README.md) and run `python3 -B tree.py` first. For a new clock-port extraction set `GEAR` to the external g15 scratch directory from [gear/run.sh](../gear/run.sh) and run `python3 -B pin.py` before the tree. Tested with Python 3.12 and OpenROAD `dcf36133a369abc8f3c5e5738cd4d82e4903c0e0`. No vendor files are saved here.
