[Model player](../README.md) · [Power table](combined.csv) · [Digital layout](digital/README.md) · [Circuit simulation](analog/README.md) · [ROM](rom/README.md) · [Bench and costs](bench.md) · [Measurement tool](measurement/README.md)

# Eight-lane removable reader at 55 nm

**The simulated link delivered the required payload. Replicating this implementation across the disc would exceed one watt before inference.** Each group of eight lanes consumed an estimated 18.05 mW with correlated four-bit traffic and 20.59 mW with random bytes. Repeating the entire group 64 times gives **1.155–1.318 W for the reader alone**, including 64 independent forwarded clocks. These are two synthetic workloads, not bounds on hardware power.

The design keeps inference off the cartridge. An RTL transmitter accepts words from a memory proxy, serializes them over eight wires and launches an inverted clock. The player receiver reconstructs words and checks framing. The work includes real synthesis, layout, timing and supply-current simulation. No chip, PCB or contact fixture was fabricated or measured.

![Power at the target rate for two paths and two traffic patterns](power.png)

## What was verified

An 8B dense four-bit model requires 4 GB per weight pass. One 16-bit scale for each 64 weights increases that to 4.25 GB. Ten passes per second need 42.5 GB/s. At 512 data lanes this means 664.0625 Mbit/s per lane, or **5.3125 Gbit/s per eight-lane group**. Each 1 GHz SDR wire carries eight data bits and two header bits per occupied slot. Continuous payload capacity is 6.4 Gbit/s per group.

The paced schedule carries 425 words in 512 slots. Each of the two traces delivered all **27,200 useful bits in 5.12 µs** on both fixed and removable paths at the nominal operating point. Continuous replay delivered the same words in 4.25 µs. [Gate-to-stimulus checks](digital/results/logs/crosscheck.log) found zero differences across 299,840 TX and RX bit comparisons, including headers and idle slots. The [fault tests](digital/results/verification.csv) confirmed that bad headers suppress frames. Only the external scoreboard detects corrupted payloads. A receiver for production needs integrity checks, recovery and synchronization.

## Power at 5.3125 Gbit/s per group

The [matched results](combined.csv) sum the digital endpoints and four analog supply integrals at the same payload and duty. Values are gross operating power. B is a fixed route. C adds a hypothetical spring contact and its coupling.

| Traffic and path | Digital | Analog data and clock | Total | pJ/useful bit | 64 copies |
|---|---:|---:|---:|---:|---:|
| Random B | 5.023 mW | 10.865 mW | 15.888 mW | 2.991 | 1.017 W |
| Random C | 5.023 mW | 15.570 mW | 20.593 mW | 3.876 | 1.318 W |
| Correlated B | 4.824 mW | 9.200 mW | 14.023 mW | 2.640 | 0.897 W |
| Correlated C | 4.824 mW | 13.227 mW | 18.051 mW | 3.398 | 1.155 W |

- **Joint cost.** C − B adds 4.705 mW per group on random data and 4.028 mW on correlated data, or 0.886 and 0.758 pJ/bit. This includes the change in driver and receiver work. The increment is already in C. At 64 groups it accounts for 0.301 or 0.258 W.
- **Idle and clock cost.** With zero data and clocks running, C draws 9.737 mW per group. Random traffic adds 10.856 mW and correlated traffic adds 8.315 mW above that state. The analog forwarded clock alone draws about 5.64 mW per group, approximately 0.361 W across 64 copies. Clocked idle is real operating demand in this design. Leakage is tabulated separately in the [digital](digital/results/power.csv) and [analog](analog/schedule.csv) outputs.
- **Per lane and per token.** Allocating the clock evenly gives 2.57 mW per lane random and 2.26 mW correlated. Moving 4.25 GB costs about 132 or 116 mJ per generated token for this replicated reader at the paced rate. ROM sensing, KV memory, inference engines, host software and voltage conversion are outside those totals.
- **ROM comparison.** A [published 2,048 × 64 macro](rom/README.md) at 83.008 million reads/s gives 0.680 mW typical and 0.630–1.210 mW across eight library corners. That describes one 16 KiB ROM with clock suppression on empty slots. The system has no implemented large memory hierarchy, so this number is kept separate.

### Why the earlier one-watt estimate changed

The [first proposal](../notes/reader-proposal.md) allowed 0.5 W extra for delivery, or 7.8125 mW per group. That is 1.5625 pJ/bit before scale metadata or 1.471 pJ/bit with it. The [initial component model](../experiments/README.md) assumed 1 pJ per bit of net dynamic delivery. Its 0.829 W estimate depended on that assumption.

The initial electrical calculation used an ideal 0.8 V signal network and subtracted local wire work. The new experiment models 1.2 V transistors, transmission and reception, a continuously toggling forwarded clock and routed digital logic. It has no equivalent integrated local reference A. **Gross C cannot be added to the old 0.5 W baseline or treated as C − A.** The stronger test is absolute. Allocating the entire watt to the link gives 15.625 mW per group. C exceeds even that threshold on both traces. Substituting the alternative detailed-length wire estimate still gives 1.141–1.303 W. A different architecture could change the conclusion.

## Physical evidence and limitations

| Study | Result and remaining risk |
|---|---|
| [Digital flow](digital/README.md) | ICsprout55 7-track RVT, Yosys and OpenROAD. Final layout has 920 instances, 974 nets and 16.06 mm of wire. Zero reported detailed-router violations. Some enclosure rules were skipped. This is an analysis floorplan, without full foundry verification. |
| [Timing](digital/results/timing.csv) | At 1 GHz, typical setup/hold slack is +48.8/+41.6 ps after repair. Fast passes. Slow at 1.08 V and 125 °C misses setup by 876 ps. At 500 MHz SDR, slow timing passes but electrical limits still fail and throughput is inadequate. |
| [Activity-based digital power](digital/results/power.csv) | Gate VCD covered all 3,415 activity pins. Zero-delay switching misses some hazards. Interconnect uses global-route estimates and a separate detailed-length sensitivity. |
| [ngspice runs](analog/README.md) | 232 unique decks using public ICsprout55 SVT BSIM4 models. PDK translation and transistor warnings remain uncalibrated. An extreme hot, heavily loaded path failed clock capture. A 350 ps data shift failed the pad guard even when the receiver decoded at center. |
| [Receiver arrival sweep](digital/results/logs/rxcheck.log) | With 165 ps late data and 25 fF RX loading, a short electrical run left 313 ps before the sampler edge. Applying that arrival to the TT receiver leaves only 16.6 ps setup slack. Another 113 ps delay gives negative slack. There is no end-to-end signoff or hardware BER result. |

Digital TT uses 1.20 V at 25 °C. Analog TT uses 1.20 V at 27 °C and a different ICsprout55 release. The tools ran separately with matched data. The digital outputs see a local 2 fF launch load. Only ngspice charges the external pF loads and simulates the physical clock wire. Analog receiver outputs use a 5 fF proxy, with larger loads tested separately. Actual return paths, IBIS behavior, package and connector S-parameters, clock skew, alignment, wear, ESD clamps and simultaneous switching across the array remain unknown.

## Prototype decision

Start with a matched fixed and removable coupon. The [costed bench](bench.md) comes to **about USD 2,927–3,527** before tax, shipping, instrument rentals, compression hardware and chip fabrication. A 500 MHz DDR LVDS implementation would validate protocol and margin. Its termination resistors alone could use 11 mW, so it cannot establish the power of this single-ended chip design. Use the [paired capture tool](measurement/README.md) with isolated, calibrated source and sink rails.

The next circuit experiment should reduce the number of forwarded clocks, shorten the data paths and use a characterized low-swing receiver. Even eliminating all analog clock power in the random case would leave about 0.957 W across the digital and data paths. A shared clock would still need fanout, routing and deskew. Test both clock and data costs before ordering a custom chip.

## Reproduce

Use Python 3.12 with the [pinned packages](../experiments/requirements.txt). The [digital](digital/README.md) and [analog](analog/README.md) guides specify the EDA versions, model sources, scripts and caveats. The PDK stays outside the checkout. The archived tests work without an EDA installation. Install the Python dependencies first.

```sh
# Check the archived data from reader-prototype/
python -m unittest -v test_reader
(cd analog && python -m unittest -v test_analog)
(cd measurement && python -m unittest -v test_reduce_energy)
python rom/rom.py --check

# Rebuild with EDA tools on PATH and network access to the pinned inputs
(cd digital && ./run.sh)
(cd analog && python analog.py --workers 8 && python plot.py)
python summarize.py
```

[Joined CSV](combined.csv) · [Calculation and plotting code](summarize.py) · [Digital reports](digital/results/logs/) · [Solver log](analog/example.log) · [Waveform samples](analog/frame.csv) · [Measurement CSV template](measurement/capture.csv)
