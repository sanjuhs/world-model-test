# Forwarded DDR clock and the timing handoff

[Study](../README.md) · [Standalone sweeps](results.csv) · [Joined transients](joined.csv) · [Interface checks](../screen.csv)

**The 1 Gb/s link passes the selected short patterns at both tested corners with the same assumed phase taps.** The 2 Gb/s case passes at typical conditions but the digital engine misses setup at slow process. There is no demonstrated 3 Gb/s reader.

## Clock circuit

[forward.py](forward.py) builds one differential pair per group. Complementary 1.2 V gate drives switch NMOS devices onto a 0.30–0.40 V wire rail. Each leg sees 10 Ω damping in addition to the selected contact and route. The light case uses 0.25 Ω, 0.65 nH, 0.8 pF to ground and 0.04 pF across the pair. The heavy case uses 0.30 Ω, 2 nH, 3.2 pF and 0.18 pF. The receiver is a continuously biased PMOS differential pair, NMOS mirror and four inverters driving an assumed 4 fF per lane. This prices clock recovery even as data stops. It does not implement a phase interpolator.

For each of [90 runs](results.csv) the simulator integrates signed current at the core predrivers, output rail, clock amplifier and distribution supplies. The parked interval is 1.2–1.8 ns after transient start. Active integration spans 24 edges after 12 warmup edges. The screen requires an edge per bit period, maximum pulse-width error 15% and levels below 30% or above 70% at the midpoints. A pass does not guarantee a correctly aligned data decision. The load is an equivalent capacitance. There is no extracted on-die clock tree between the receiver and all lanes.

| Clock sharing | 1 Gb/s per wire | 2 Gb/s | 3 Gb/s |
|---|---:|---:|---:|
| 16 data wires | 16.51 mW | 24.76 mW | 32.93 mW |
| 32 | 9.36 mW | 14.59 mW | 19.77 mW |
| 64 | 5.78 mW | 9.49 mW | 13.18 mW |

Table values are the standalone differential clock path extrapolated across 512 wires at 0.30 V and 0.8 pF, typical 1.20 V core, 27 °C. The data samplers' local clock buffers and digital sequential logic are additional. A parked 32-wire clock costs 0.285 mW per group. The standalone corner sweeps at 0.35 V use 1.08 V / 85 °C slow or 1.32 V / 0 °C fast. The heavy slow 3 Gb/s clock produces no valid edges. The joined slow tests below instead use 125 °C to match digital timing.

## Joined transistor circuit

[join.py](join.py) combines the [data serializer, line and two-phase receivers](../analog/README.md) with the actual differential clock. Two neighboring data wires are explicit. The other clock sinks use the equivalent load, reduced by 8 fF for the explicit pair. Every sample uses the recovered edges. The local phase buffers and their fanout belong to the data rails. The upstream clock energy is integrated once on its own four rails and shared by the group. All results are per raw data bit including any attempted work on failed patterns. No energy credit is given for unverified payload.

The clock reference crosses half its supply at a programmable launch offset after mux select. This offset is one half bit interval less the approximate clock path delay plus the tested phase. The delay preset is 276 ps for the light channel or 426 ps for the heavy one. The preset stays fixed when process changes. At 1 Gb/s with a 250 ps phase adjustment, the light clock launches 474 ps after select. At 2 Gb/s it launches 224 ps after select. These offsets are design inputs. Acquiring and maintaining them will consume power. No circuit drives the ideal reference, select timebase or clock input. No power for these sources is silently assigned to the passive joint.

Signed energy for each analog supply equals the time integral of −V × I divided by the raw bit count. The signed work of the ideal external data and select pins is reported separately. The digital block already has 2 fF on each output. The paired held receiver outputs drive assumed 10 fF loads. The other 30 data lanes, substrate, package bounce, reference distribution, amplifier offset, ESD and inter-pair coupling are absent. The unmodified negative Dvt0 warning is recorded. This is an exploratory use of the public ICsprout55 community ngspice conversion.

## Connecting to the digital paths

[The 32-wire repaired implementation](../digital/interfaces.csv) has typical TX arrival of 257.042–409.139 ps after the source clock. The [handoff test](handoff.csv) rounds outward to 257–410 ps. Direct selection starts at the source clock. Delayed selection starts 207 ps later so the same data arrives 50–203 ps into mux operation. At 2 Gb/s and 300 ps phase, direct selection corrupts 18 of 128 random bits at the late arrival. With delayed selection and 250 ps phase, both timing bounds pass. We check equal earliest or latest arrival across both bits. There is no exhaustive relative skew or intermediate arrival sweep.

The next rising recovered edge must see **both** held phases stable together. The 1 ps resolution search uses 0.30 V guard beyond the switching midpoint. Subtract the [required input windows](../digital/interfaces.csv) from the [observed intervals](handoff.csv). This includes the digital path uncertainty. At typical conditions the required stable window extends from 154.918 ps before the edge to 135.824 ps after. At 2 Gb/s the observed intervals are at least 361 ps before and 156 ps after for the selected light-channel endpoints. This leaves about 206 ps setup and 20 ps hold before additional skew and jitter.

- [Fixed delays](fixed.csv) retain 207 ps select delay and apply the slow digital output bracket of 451–704 ps at 1.08 V, 125 °C. Both extremes pass at 250 ps phase. The late case at 100 ps phase leaves 22.1 mV of pad guard, below the 25 mV requirement, even though the bits match.
- [Retuned delays](slow.csv) test a 401 ps select tap at that same slow corner using 64 bits per run. The slow clock may arrive roughly 280 ps later. The analysis accounts for this latency when pairing the expected edges with their actual crossings. It does not move the stimulus to obtain a pass.
- [Screen results](../screen.csv) require digital timing, correct bit and held-pair decisions, analog guards and the RX aperture. They do not establish risk of rare errors or manufacturing yield. The timestamp conventions assume the digital valid protocol has been adjusted for the fixed pair latency. The gate-level testbench and transistor simulations are separate.

## Reproduce

Use [the data study prerequisites](../analog/README.md#reproduce). In this directory run the following. Each tool accepts an optional external model cache via `--models`. Clock waveforms and device models stay outside the repository. The scripts for slow trials set process-wide core voltage, so run them in their own processes.

```sh
python3 -B forward.py --workers 3
python3 -B join.py --workers 5
python3 -B handoff.py --workers 3
python3 -B slow.py --workers 2
python3 -B fixed.py --workers 2
```
