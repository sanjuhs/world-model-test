# Crossing the 0.70 V / 1.20 V reader boundary

[Encoded stimulus](windows.csv) · [Gate comparison](encoded_gate.csv) · [32-wire encoded replay](encoded.csv) · [Per-group estimate](encoded_group.csv) · [Older stimulus](array.csv) · [Devices](cells.py) · [Tests](test_translation.py)

**Directly connecting the two digital voltage domains is a poor assumption.** The nominal 1.20 V ICsprout55 input inverter draws 9.22 µW with its input held at 0.70 V. Across 128 high inputs that would be 1.18 mW. It also fails two supply/process stress cases. A differential converter reduced the same simulated DC cost to 1.66 nW per high input. Charging its gates requires a larger digital TX driver load. On receive, the smaller low-voltage output swing costs extra stages to meet timing.

The evidence comes from 55 nm transistor simulations with low and high supplies. The [ASAP7 transmitter and receiver](../predictive/reader/README.md) enter through separate timing, capacitance and power reports. An actual connection between processes with **under 0.54 fF residual TX capacitance** is an open design problem. No package, joint timing closure, 7 nm transistor, ROM, full player or silicon measurement is represented here.

## Encoded results to carry forward

At a 196-cycle frame period, the digital endpoints and interpolated analog chain together draw **6.382 mW per group on random traffic or 5.798 mW on quantized traffic** at nominal conditions. Fully clocked quiet costs 3.008 mW. The higher utilization 138-cycle case costs 7.798 and 6.968 mW. These are conditional rail costs before external clocks, phase generation, memory, bridge logic, inference or conversion loss.

| 32 wires, 512 raw bits per case | Analog fJ/bit | Minimum pad margin mV | Arrival range ps | Max slew ps |
|---|---:|---:|---:|---:|
| TT random | 103.17 | 75.59 | 294–368 | 39.55 |
| TT quantized | 90.53 | 74.60 | 294–368 | 39.54 |
| SS random | 81.88 | 31.06 | 325–465 | 91.25 |
| SS quantized | 72.44 | 27.00 | 324–472 | 91.34 |

All 2,048 decisions passed the wide interface check. Both SS rows fail the narrower timing and slew targets, with only 2.00 mV left beyond the 25 mV pad guard on quantized traffic. The sampled TT quantized waveform costs 2.70 fJ/raw bit more than the older translated quantized pattern. Random costs 3.16 fJ/raw bit less.

## Which traffic should price an encoded reader?

The older 32-wire test used eight-bit streams from [slice_payloads.csv](../../experiments/data/slice_payloads.csv). The fixed-frame system instead sends a comma, 136 masked 128-bit payloads and an XOR trailer. Phase `p` on wire `j` carries bit `4*j+p`. [Reconstruction](encoded.py) matches all 1,656 words of each post-clock-tree [digital gate replay](../predictive/reader/audit.csv), including the markers and trailers. The gate hashes and mismatch counts are in [encoded_gate.csv](encoded_gate.csv).

| Traffic | Serial transitions / 512 | Phase transitions / 512 | Adjacent wires different / 496 |
|---|---:|---:|---:|
| Old random | 276 | 256 | 247 |
| Encoded random window | 256 | 254 | 248 |
| Old quantized | 178 | 212 | 255 |
| Encoded quantized window | 180 | 242 | 207 |

Each column counts a different physical event. Consecutive UI on a wire change the line voltage. Every fourth UI changes a phase's input and held output. A difference between neighbors affects coupling. For the full encoded traces, phase toggle fractions are 49.67% random and 48.46% quantized. The older quantized sample has a 41.41% phase toggle fraction.

[Window selection](windows.csv) examines all 1,653 contiguous four-word windows of each 12-frame active trace. Count cyclic transitions with lags 1 and 4 within each 16-UI window. Minimize squared distance to the two medians, then distance to median simultaneous adjacent-wire differences, then starting word index. The selected windows hit both temporal medians exactly. Zero-based offsets are 44 and 484. All four source hex words per sample are saved. Repetition changes the first boundary and omits the rest of the stream. Median toggle activity alone does not characterize rare transitions, average energy, error probabilities or worst-case setup.

## What the electrical simulation changes

[The circuit](channel.py) replaces the two input inverters and final sense buffer inside the [earlier analog array](../analog/README.md). It retains 32 lines at 2 Gb/s, 0.30 V line swing, a shared reference, 0.8 pF contact and trace model, 0.2 pF additional capacitive load, adjacent coupling, 25 mV offset and deterministic ±20 ps phase displacements. One quartet occupies 2 ns. The 32-wire runs include 128 input converters and 128 sense outputs. All transistors use the ICsprout55 SVT 1.2 V device models, including devices powered from the lower rail.

* The TX `stack` variant generates a complement locally with a lower-rail inverter. Each branch uses three 360 nm NMOS fingers pulling against a cross-coupled 360 nm PMOS. A second series PMOS controlled by the input weakens the keeper while switching. The opposing branch restores the high level. The existing high-rail 2× inverter drives the multiplexer. The [basic cross-coupled pair](cells.csv) without this weakening fails SS.
* At RX, the original sense-hold NOR output drives two 5× high-rail inverters. These present opposite polarities to a low-rail output inverter and an auxiliary pull-up NMOS. The `boost` device multiples are 11 PMOS, 3 pull-down NMOS and 9 assist NMOS. Unit PMOS/NMOS widths are 720/360 nm at 60 nm length. A 10 fF load models the input and local wiring. [Sizing](sizing.csv) uses `m_p_n_k` for buffer strength and the three output multiples. The [tap alternative](tap.csv) uses the complementary NOR outputs directly, increasing latch loading and bypassing both added high-rail inverters.
* TT uses 1.20/0.70 V at 27 °C, SS 1.08/0.63 V at 125 °C. The digital libraries use 25 and 100 °C respectively. These are separate conservative port comparisons. [Standalone cells](cells.csv) also cover FF at 1.32/0.77 V and 0 °C, slow-N/fast-P, fast-N/slow-P and other voltage stresses. Whole-array runs cover TT and SS only. The model's negative Dvt0 warning is retained. Operation of low-voltage subcircuits beyond characterized standard-cell conditions is exploratory.
* Single-cell tests integrate the two supply currents over four alternating edges in 8 ns after warmup. `total_fJ_edge` includes static draw in that window. Separate DC sweeps give the parked input powers. `input_max_fF` is the largest absolute integrated signed input charge divided by the input step. This nonlinear charge estimate cannot replace extracted pin timing. The TX load is 4 fF and RX load 10 fF in [cells.csv](cells.csv). The independent [sweep](sensitivity.py) varies load and input slew. The `reference` rows use the old high-voltage boundary.

## Electrical and timing screens

[Pin budgets](pins.csv) come from the [5 fF unbuffered TX output](../predictive/reader/timing.csv), the [both-gated RX phase inputs](../predictive/reader/inputs.csv) and the [wider RX sensitivity check](../predictive/reader/guard.csv).

* At TT, 50% TX input arrivals to the converter span 156–195 ps after launch with 80 ps 10–90% slew. SS uses 222–287 ps and 120 ps. These enclose the separate digital results on the slow side. The largest TX converter input estimate is 4.467 fF, exceeding the 2 fF digital assumption. At the 5 fF price the smallest balance is 0.533 fF. At [ASAP7 on-die wire capacitance](../predictive/physical/handoff.csv) that balance buys just 2.99 µm on M4 or 3.27 µm on M7 before any die boundary. A buffered endpoint, encapsulation, ESD, pads or a die-to-die link would need new loading, timing and energy characterization.
* The analog channel samples and captures at 475/400 ps TT and 665/540 ps SS as before. Check the pad margin over ±25 ps, verify held outputs one UI after local evaluation and check 25%/75% levels at capture. `setup_ps` and `hold_ps` are contiguous analog guard intervals at capture, before digital timing. Pin checks separately require exactly the expected transitions and 50% crossings in the digital phase window after subtracting the phase number times 500 ps. The nominal screen uses 270–430 ps with **10–90% slew** of 5–50 ps. The wide screen uses 270–500 ps and 5–100 ps, following the predictive library thresholds. The earlier 55 nm report used 30–70% slew. Quiet has no transitions and is excluded from the timing pass count.
* The maximum RX input load is 7.180 fF, leaving 2.820 fF for interconnect. In the [two-lane comparison](channel.csv), the plain low-rail inverter misses SS with 220.2 ps slew. The selected design passes at 90.95 ps. At [15 and 25 fF](loads.csv), SS fails at 106.1 and 137.7 ps. Reducing maximum solver step from 3 to 2 ps changes the 10 fF two-lane total by less than 0.025% at both corners. The two-lane decks retain the whole shared reference and phase loads, so their absolute fJ/bit cannot price a 32-lane group.
* Output excursions above and below the lower supply range appear as positive fractions of that supply in `high_excursion` and `low_excursion`. Overshoot near 10% needs device reliability and clamp checks. The receiving input is a capacitor. The direct tap saves 7.86 fJ/raw bit at TT random (98.46 fJ/bit) and 6.51 fJ/raw bit on the older quantized trace (81.32 fJ/bit). Both pass the wider screen through SS, but the tap also produces a negative excursion of 10.37% of the low rail at SS. The buffered version stays near 0.05% below ground. This experiment does not establish oxide safety, power sequencing, cross-rail isolation, calibration, mismatch tolerance, coupled package return currents or BER.

## Accounting

[The paired table](paired.csv) verifies source-deck hashes against [prior active](../analog/handoff.csv) and [idle](../analog/idle.csv) data. With that older stimulus the added converters raise TT energy from 96.96 to 106.33 fJ/raw bit random and 80.07 to 87.83 fJ/raw bit quantized. A 32-wire group has 64 Gbit/s gross activity at full duty. This adds 0.599 and 0.496 mW respectively to the analog rails. The random delta includes 1.41 fJ/bit in the TX multiplexer and 7.96 fJ/bit in the RX block including the lower supplies. Additional TX input charge belongs to the digital TX output load.

**Using only the isolated cells would underprice the adapters.** [Multiplying the isolated-device deltas by the number of switching pins](check_cells.csv) predicts 7.92 fJ/raw bit added on TT random, 15.4% below the 9.36 fJ/bit integrated result. Most of the gap appears at RX. The isolated test omits the changed loading on the sense-hold latch and uses a fixed input slew. Across the four active cases the shortfall ranges from 13.4% to 15.4%.

The [transient analysis](channel.py) integrates signed rail draw with both new lower rails counted once. One fJ per slot at 64 Gbit/s costs 0.064 mW. The clocked quiet analog cost is 2.795 mW including the 0.45 mW divider. Interpolate from quiet to continuous by 138/period. Add simulated digital TT TX at 5 fF and the gated RX at 30 fF once. Payload is 64 × 136/period Gb/s, including scales. At period 196 the [older stimulus](group.csv) gives 6.525 mW random and 5.677 mW quantized. The separate [encoded estimates](encoded_group.csv) instead use the median windows. There, deltas from the older control also include the change in traffic. No forwarded clock, external phase control, ROM, bridge logic, inference or conversion loss is included. Do not add the earlier analog totals again.

## Reproduction

Use Python 3.12, NumPy 2.2.6 and ngspice 47. The [shared loader](../../reader-prototype/analog/analog.py) pins and verifies the four [community model files](https://github.com/openecos-projects/icsprout55-pdk/tree/c8af27462417697b366abfd0d438295e0a8517e6/community/pr-58/model/ngspice). Set MODELS to an external cache directory or use the temporary default. Temporary decks and model files never enter this folder. Set CHECK_BASE to the check_base subdirectory from the [predictive reader build](../predictive/reader/run.sh) to rerun the optional direct gate VCD comparison.

```sh
python3 -B test_translation.py
sh run.sh
```

The first command checks the saved tables without a PDK. The second regenerates the simulations with at most four workers per sweep. To rerun just the selected fixed-frame electrical replays, run `python3 -B encoded.py` and then `python3 -B budget.py`. The [tests](test_translation.py) recreate input decks and verify their digests, supply sums, known failures and active/quiet accounting.
