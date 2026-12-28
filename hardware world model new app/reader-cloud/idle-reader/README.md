# Clock gating at the loaded 55 nm receiver

[Power](power.csv) · [Timing](timing.csv) · [Gate checks](icg.csv) · [Activity](activity.csv) · [Faults](faults.csv) · [Build matrix](cases.csv)

**Holding the 128 data and 128 parity registers during idle cuts estimated RX clocked-idle power by 84% with 16 registers per gate.** The benefit shrinks to 12% at 196 clocks per frame and under 1% at 138. This version leaves only 3.5 ps hold slack and misses the preferred 920 ps handoff. If 920 ps is firm, only the parity-only eight-register version clears it among the gated trials. That version saves 0.12 mW per receiver at 196 clocks and costs 0.16 mW more at 138.

## Matched receivers

RX only, one group of 32 lanes. Each of 131 bridge outputs drives 100 fF. Power is in mW at TT, 1.2 V and 25 °C with a 500 MHz root clock. Each active cell gives random / correlated payloads. Timing columns give worst cases across TT, SS (1.08 V, 125 °C) and FF (1.32 V, −40 °C), in ps.

| Build | Idle | 138 clocks | 196 clocks | Area µm² | Latest output | Setup / hold |
|---|---:|---:|---:|---:|---:|---:|
| hbase | 2.380 | 6.700 / 6.557 | 5.423 / 5.323 | 3616 | 913 | +52.7 / +24.7 |
| hboth8 | 0.509 | 6.834 / 6.694 | 4.962 / 4.864 | 3679 | 971 | +29.1 / +34.2 |
| hboth16 | 0.373 | 6.639 / 6.498 | 4.785 / 4.686 | 3624 | 1030 | +4.9 / +3.5 |
| hparity8 | 1.592 | 6.863 / 6.719 | 5.305 / 5.203 | 3637 | 896 | +46.7 / +18.1 |
| hparity16 | 1.561 | 6.880 / 6.733 | 5.308 / 5.204 | 3768 | 936 | +16.6 / **−0.6** |

The regenerated hbase matches the [earlier loaded control](../reduction/phy/drive/README.md) at both 50 and 100 fF. The [transform](transform.py) gates the parity update with the existing valid-or-trailer enable. In both-bank versions the data register captures only during the 137 body beats including the trailer. Its value is unspecified outside qualified use. Framing, abort and header detection keep running. Yosys identifies gated banks. Splitting ICGX4H7R cells limits fanout per gate. The five power candidates retain DFFQX3 and BUFX16 drive, 102 µm sides, matched clock-tree settings and identical stimulus. Twelve further variants explore group sizes, drive and floorplan in timing only.

## How to use the numbers

Each 138-clock frame delivers 136 × 128 payload bits. The 196-clock run adds 58 quiet clocks. Throughput is 63.072 or 44.408 Gb/s per receiver. For always-clocked intervals, charge idle mW once and add incremental pJ/bit × payload Gb/s. Alternatively use the corresponding total mW once. In random 196-clock runs the hboth16 incremental cost is 0.09934 pJ/bit versus 0.06853 for hbase. Charging only the lower idle cost would overstate savings. Eight receivers at this pace save 5.11 mW on their supply rail. If a system already stops the root clock between bursts, these idle savings do not apply to those phases. The estimates include the bus load once and exclude TX, analog front end, bridge logic, memory and inference.

## Verification and limits

* [Gate replay](../reduction/phy/drive/replay.sh) pairs each RX with TX73 and a behavioral serializer. Each active VCD covers 12 verified commits after warmup, 208,896 payload bits. Each gated branch shows 1,644 rising edges in either active window and zero in quiet. Activity covers all annotated design pins. The independent bus-transition check predicts the 50-to-100 fF switching difference within 4 nW.
* [Fault injection](../reduction/fixed/faults.sv) repeats 430 cases per measured build. Each accepts clean data and rejects 427 cases. The XOR trailer misses two flipped bits in the same column across words and a word swap. Do not use it as complete integrity protection.
* Timing uses propagated clocks, global-route parasitics, 50/20 ps setup/hold uncertainty, 12 phase/input guard cases, and explicit setup and hold reports for every clock-enable pin at 100 fF. The common output deadline is 1,050 ps after setup uncertainty. The tighter 920 ps repair target already fails for both dual-bank power candidates at 50 fF. The CSV retains both checks. Only unused balancing outputs lack parasitic annotation.
* Power uses zero-delay functional gate VCD and a virtual clock after STA so local gating remains visible. Glitches, physical coupling, jitter, process variation within one die and actual bridge wiring need further checks. Positive isolated margins do not establish integrated closure.

## Reproduce

Run `python3 -B test_idle.py` against the archive. For regeneration use the [same environment as the RX control](../reduction/phy/README.md), Python 3.12, Icarus 13, Yosys c12172f, OpenROAD dcf3613, absolute `PDK` and `OR_BIN`. Run `JOBS=3 sh run.sh`. Raw design files stay in the printed temporary directory. To regenerate the tables from that directory run `python3 -B collect.py "$SCRATCH"`.

## What happens to the total input

The [110 system rows](system.csv) use the [one-position reference](../direct/README.md) and [three-position fused engine](../arithmetic/README.md). At 72 groups and 152.56 tokens/s, 63.58% of the interval is in 196-cycle transfers, 7.93% is other clocked time, and 28.49% already has the receiver clock stopped. The [substitution](system_rx.py) counts measured transfer power, clocked idle and stopped-clock leakage separately. At 160 cycles it interpolates incremental energy per trio between the two measured periods.

On random input, hboth8 saves **35.32 mW** at the input and takes the estimate from 5.0085 to **4.9732 W**. Its latest output fits the 1.05 ns [bridge test](../reduction/handoff/README.md) with 79 ps of arrival headroom. hboth16 saves 45.20 mW with just 20 ps. hparity8 saves 11.04 mW. The direct 12-group estimate at 10 tokens/s falls from 0.8981 to **0.8851 W** using hboth8. A hold failure excludes hparity16. The endpoint screen checks isolated timing and maximum output slew. It leaves physical route delay, minimum slew and clock skew for integration.

Use `python3 -B system_rx.py` to regenerate the table and `python3 -B -m unittest test_idle test_system_rx` to validate it.
