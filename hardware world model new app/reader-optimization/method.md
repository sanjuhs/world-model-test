[Optimization study](README.md) · [Speed study](fast.md) · [10-token/s budget code](budget.py) · [Complete scenarios](data/system.csv)

# How close is ten tokens per second to one watt?

## What goes into the estimate

This is a batch-one decode estimate for a stationary storage-only cartridge feeding a player. With weights and scales, each token requires 34 Gbit across the interface. A 1 GHz wire transmits eight useful bits in ten clocks. Across 512 wires a duty of 425/512 gives 340 Gbit/s. The modeled 512-wire implementation consists of independent groups with their own forwarded clocks. It excludes array-wide supply noise and synchronization.

The [three-stage schedule](data/direct.csv) can deliver 10.51 tokens/s before pacing to ten. **425/512 is a time average.** The source must burst at up to 51.2 GB/s during dense operations, with lower activity during attention. Capping every busy interval at 42.5 GB/s would leave no time for attention. The electrical and digital traces approximate energy at average occupancy. A different clustering of idle periods can change switching.

The [scenario rows](data/system.csv) use the following accounting at 32 wires per clock, reduced drive, 1.35 pF and 1.08 V analog. All powers below are for the entire projected 512-wire system. The two columns are different synthetic inputs and do not form a statistical confidence interval.

| Term | Correlated mW | Random mW | Basis |
|---|---:|---:|---|
| Data plus forwarded clock, driver and receiver | 207.6 | 269.4 | [ngspice](analog/results.csv), four rails including capacitive loads |
| Digital reader | 192.6 | 198.8 | [Routed activity](digital/results.csv), typical 1.2 V |
| Dense dot products | 63.2 | 66.4 | [250 MHz signed W4 × A8](compute/results/power.csv), active and clocked idle |
| Packed weights in player SRAM | 75.8 | 75.8 | [256 × 128 option](buffer/estimates.csv), one write and one read |
| ROM and local source delivery | 102.0 | 102.0 | Assumed 0.30 pJ/bit |
| Attention arithmetic | 10.7 | 10.7 | Assumed separate 2 pJ/MAC |
| KV cache reads and appends | 85.9 | 85.9 | Assumed 4 pJ/bit at context 2,048 |
| Other token work and shared control | 110.0 | 110.0 | Assumed 3 mJ/token plus 80 mW |
| **Modeled rails** | **847.9** | **919.0** | Before unpriced circuitry and losses |
| **Input at 90% efficiency with 50 mW extra rail load** | **997.7** | **1,076.7** | **99.77 / 107.67 mJ per token** |

Totals use unrounded values. The [old coefficients](../experiments/decode.py) are retained for ROM, KV, separate attention, shared overhead and miscellaneous work. The reader and dense MAC terms replace their old estimates. The old 20 mW link bias, 1 pJ/bit assumption and 0.5 W comparison are excluded. Analog accounts for external loading once. Digital outputs see a small internal load. The analog RX loads model the drive into digital inputs. There is no separate extra line-capacitance charge.

The 50 mW allowance and 90% converter efficiency are **assumptions**, chosen to expose headroom. Extra rail demand includes any unpriced level shifters, phase adjustment, activation distribution, scale processing, SRAM steering, synchronization, regulator quiescent power and interconnect beyond existing allowances. The estimates exclude the display, speaker, wireless link and battery charging. A large ROM implementation, standby leakage, compute array distribution and the complete inference algorithm are unverified. The [single 16 KiB ROM result](../reader-prototype/rom/README.md) is a reference only.

## What would overturn the result?

- The favorable case permits **52.10 mW total** for unpriced rail loads at 90% conversion, leaving only **2.10 mW** above the illustrative allowance. Random inputs already exceed the available 900 mW on the rails by 19.04 mW. Even with perfect supply conversion, the random input has about 81 mW left for everything omitted.
- A 128-engine array provides 256 GMAC/s peak. Delivering 80 GMAC/s corresponds to 40 active engine equivalents plus 88 clocked idle equivalents averaged over time. All 128 can work on a burst. The estimate assumes no operand changes during idle work. If the 30% scheduling inefficiency consumes active power, the correlated input becomes **1.013 W**.
- The synthetic correlated bitstream represents every payload position with four-bit data. If 1/17 of the bits for group scales switch like random traffic, a linear mixture of the reader terms gives **1.002 W**, keeping MAC activity fixed. [Both stress tests](data/scale_stress.csv) are separate and approximate. The [different-word control](data/disjoint.csv) changes only the analog term and yields 0.992 / 1.071 W. [The general sweep](data/sensitivity.csv) varies the per-access buffer cost and supply assumptions.
- The 32-lane 0.90 V extrapolation gives 0.927 / 0.985 W before any timing penalty. This lies below the voltage range of the available digital libraries. It cannot qualify a product. Even at 1.08 V the analog TT sweep and the slow, hot digital library represent different conditions.

## Timing, buffering and the next experiment

[The timing calculation](alignment.py) uses the receiver input path's +54.594 ps setup margin at a latest arrival of 600 ps after the prior edge. This leaves a required lead of 345.406 ps before the next edge, including the specified uncertainty. The 32-wire TX spread from independent extrema was 198.385 ps. At 200 ps skew the [late-launch run](analog/late.csv) left 338.413 ps at 1.08 V, which gives **−6.993 ps**. The [ideal phase sweep](data/alignment.csv) shifts the receiver sampling edge by 50 ps and obtains +43.007 ps on that path. The overall 32-lane digital setup slack is only +8 ps. A real delay circuit, both hold and setup extremes, level shifters and slow-corner repairs still need validation. No clock trim was implemented in the RTL.

[The transfer comparison](data/throttled.csv) treats one buffer pair as a receiver-only implementation. The ROM must issue directly with a 10 ns start delay per tile, then keep pace with the wire. At least one ten-clock frame is charged for each partial frame. With two pairs, the original scheduler includes a separate transmitter SRAM stage. Its write rate is limited to each macro configuration's capacity at 250 MHz. Both options exceed 10 tokens/s in the timing model. The 75.77 mW player-side term already pays for filling one half while draining the other.

**Cheaper buffer experiment.** Instead of paying for two 544 KiB tile stores, distribute 4,096 payload bits per 10 ns slot into 15 or 16 complete 272-bit weight groups, carrying a partial group across slots. A 128-engine array has 1,024 MACs per 4 ns beat, enough for 16 groups given a suitable routing and reduction network. [The queue simulation](data/fifo.csv) runs 20,000 trials per condition, 425 consecutive full slots, service every 4 ns with independent 70% readiness and one injected pause. At a 256 ns pause the observed maximum was 30 frames, or 15,360 bytes. A **32-frame, 16 KiB FIFO** could be tested with backpressure. This cuts capacity by 68×. It cannot guarantee no overflow during longer stalls and it still pays read/write energy if every weight goes through SRAM. Test a direct bypass for ready frames before claiming energy savings. The FIFO result is separate from the headline power estimate.

## Reproduce

Use Python 3.12 and the [pinned Python packages](../experiments/requirements.txt). From this directory the verification script runs offline. The table rebuild uses the archived circuit, digital and library reports. It takes no cloud services or model downloads.

```sh
./verify.sh
python3 speed.py
python3 alternatives.py
python3 budget.py
python3 alignment.py
MPLBACKEND=Agg python3 plot.py
./verify.sh
```

For fresh solver runs, follow the [ngspice](analog/README.md), [reader](digital/README.md), [dot-product](compute/README.md), [SRAM](buffer/README.md) and [local GPU](local/README.md) instructions before rebuilding tables. The [original digital version pins](../reader-prototype/digital/README.md) and [analog source notes](../reader-prototype/analog/README.md) apply. The studies use distinct public ICsprout55 views. Keep PDK files and large temporary solver outputs outside the repository.

The archive includes per-run rail integrals, timing and activity reports, deck hashes, all scenario parameters and raw local benchmark samples. Transistor waveforms and physical design databases are regenerated on demand. The offline tests verify calculations, accounting, hashes and functional check counts. They cannot establish hardware energy, BER, generated language quality or physical timing closure.
