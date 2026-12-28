# Fixed-frame 55 nm reader endpoints

[Protocol](../fixed/reader.v) · [Timing](timing.csv) · [Output windows](ports.csv) · [Guard sweep](guard.csv) · [Power](power.csv) · [Combined](pair.csv) · [Gate replay](audit.csv) · [Faults](faults.csv)

The 32-lane pair passes the digital 500 MHz screen including mask handling, packet framing and the XOR trailer. At typical process, one TX73 and RX89 pair costs **5.940 mW** for continuous synthetic random traffic, including **3.428 mW** while idle with clocks running. This baseline uses only 5 fF at each RX output. A [separate bridge-load study](drive/README.md) tests heavier loads.

| TT at 1.2 V, 25 °C | Payload Gb/s | Random mW | Correlated mW | Random pJ/bit |
|---|---:|---:|---:|---:|
| Continuous, period 138 | 63.072 | 5.940 | 5.840 | 0.09418 |
| Three-frame bursts, period 196 | 44.408 | 5.193 | 5.123 | 0.11694 |

Each active [gate replay](../fixed/tb.sv) checks 24 frames including warmup. A [clipped window](clip.py) counts 12 starts and 12 commits in 1,656 or 2,352 cycles after warmup. The numerator counts the two endpoints and their clock trees. The denominator is 12 × 136 × 128 = 208,896 accepted payload bits, including scales and excluding headers, trailers and idle. The 196-cycle setting sends three 138-cycle frames followed by 174 empty clocks. For partial duty, use idle plus incremental energy per bit, or the full energy at the tested duty. Charging both would count idle twice. Quiet clocks keep running after a full random warmup and drain.

## Timing and boundaries

[The build](build.sh) extends the [earlier constraints](../../digital/reader.sdc) to the frame mask. At TX, 300–400 ps input arrivals, a 2 fF output load and a half-cycle deadline give 67.5/17.8 ps SS setup/hold slack. The RX sees phase-zero data at 300–400 ps, plus 500 ps per phase. TT, SS (1.08 V, 125 °C) and FF (1.32 V, −40 °C) use 50/20 ps setup/hold uncertainty. The 89 µm square RX's SS setup/hold slack is +22.6/+15.1 ps. Its smaller area and lower power than the 96 µm variant motivate its use here.

The guard sweep also tests 270 ps minimum with 335, 400 or 430 ps maximum, and 5, 19, 34 or 50 ps slew. RX89's worst input-path slack across these cases is +41 ps. Its latest SS output arrives at 915 ps with maximum transition 505 ps. A downstream bridge must tolerate the actual per-pin windows after wiring. The TX and RX are independently routed. The [behavioral channel](../../digital/front.sv) checks ordering and phase capture with idealized delays. No analog mux, sampler, clock generator, connector, ROM, bridge, retry or inference power is included. Placement, global routing and functional VCDs estimate activity without post-route glitches. Every reported activity pin was annotated. The missing RC drivers were dummy clock outputs.

In [430 directed tests per layout](../fixed/faults.sv) a single-bit flip on any of the 128 selected payload or trailer positions was rejected. Flipping the same column twice, or swapping two payload words, changed two results and still committed. XOR alone is insufficient for data integrity. Payloads must remain provisional until commit.

## Reproduce

Run `python3 -B check.py` for the archived tables. For a fresh build use Python 3.12, Icarus 13, Yosys c12172f, OpenROAD dcf3613 and the [external H7CR cache](../../../reader-prototype/digital/README.md). Set `PDK` to the absolute cache path and `OR_BIN` to OpenROAD, then run `sh run.sh`. Logs, clocks, netlists and replay files remain in the printed scratch directory. Reprocess it with `python3 -B collect.py "$SCRATCH"`.
