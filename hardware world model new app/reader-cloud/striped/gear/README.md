# One 55 nm lane from 64 bits to four phases

[RTL](gear.v) · [Gate replay](activity.csv) · [Power](power.csv) · [Capture subset](capture.csv) · [Timing](timing.csv) · [Input limits](inputs.csv) · [Input capacitance](pins.csv) · [Output phases](ports.csv)

One **g15** lane delivers 2 Gb/s at 500 MHz. At TT, 1.2 V, 25 °C and 5 fF per output it consumes an estimated **0.29546 mW** during continuous random transfer and **0.11509 mW** with the clock running and no transfer. This is storage-side digital logic. The 64-bit source, its routing and any extra staging, physical phase mux, driver and receiver are separate. A model using this lane in place of the original TX should remove that TX charge.

## Interface

The rising edge with `rst_n && run && take` samples a pre-encoded 64-bit word and launches bits 3 through 0 as four parallel phases. `tx_data[0]` is serialized first. The 60 remaining bits enter four gated banks of 15 registers. Subsequent active edges launch successive four-bit slices. The next word starts 16 active edges after the last, or 32 ns for continuous transfer. The upstream source may change after the take edge and must present its next word by the next take. No bit alignment or header insertion is performed here.

A low `run` on a rising edge pauses the cursor and drives a zero nibble. Resume at an arbitrary nibble boundary. Synchronous reset discards any remainder and suppresses take. The [testbench](tb.sv) checks every transfer and the [ideal four-phase channel](../../digital/front.sv) lane, including pauses at all 16 phases, restart and random gaps. After reset, provide the first source word before enabling run.

## Energy and replay

| TT stimulus | Idle or random mW | Correlated mW | Random incremental pJ/raw bit |
|---|---:|---:|---:|
| Clocked idle | 0.11509 | — | — |
| P=138 | 0.29546 | 0.29279 | 0.09018 |
| P=163 | 0.26788 | 0.26556 | 0.09024 |
| P=196 | 0.24217 | 0.24020 | 0.09025 |

[The packer](pack.py) uses the [fixed format](../../reduction/fixed/reader.v) with its offline mask and trailer. Each sample concatenates one trio from each of 32 lanes to balance the bit positions. The short input data set repeats every four trios. This synthetic sample includes lane joins. It does not represent trained model statistics. A trio has 414 active clocks followed by 3P − 414 paused clocks. Each active window checks 828 words, 52,992 physical bits and 52,224 payload bits after a full warmup. Each gated sink receives 828 rising edges and none during quiet. Pulse-count checks use the gate VCD. A separate [stress test](stress.csv) covers restarts and arbitrary pauses.

Use total mW at matching duty, or quiet mW plus incremental pJ/raw bit times Gb/s. `incremental_pJ_bit` uses payload bits including scales. [Instance-level metering](bank.sh) attributes 0.01991 mW quiet and 0.06096 mW active to the 60 holding registers and their four clock gates. That is 1.314 pJ per capture above quiet in random P=138. A proportional estimate of 1.401 pJ for 64 bits is only a sensitivity for an **additional** upstream register with comparable loads. It excludes central clock distribution, upstream wiring and input delay cells. The internal bank is already in the lane total.

## What closes

A 55 µm square uses 775 µm² of cells. The [strict control](gear.sdc) applies 300–400 ps input arrival, 50 ps transition, 50/20 ps setup/hold uncertainty and a 950 ps effective TX deadline. With 5 fF on each output the latest phase at SS (1.08 V, 125 °C) is 471 ps. The worst nominal setup/hold across TT, SS and FF (1.32 V, −40 °C) is +91.4/+126.8 ps. The slow take feedback reaches 1,239 ps with 611 ps reported slew. A remote scheduler must accommodate it separately. The phase table preserves OpenSTA-reported transitions. Liberty uses 30–70% thresholds and a slew derating factor of 0.5. Recheck the slew convention at the analog boundary.

- **Data-only timing.** The [extended screen](input.tcl) keeps control and internal paths at one cycle. A ROM read issued one cycle after the previous take has 15 cycles until the next take. Only `in_data` gets setup 15 and hold 14 in the conditional screen. This requires a deterministic source schedule, no premature overwrite and a stable next word before take. The [late gate replay](late.sh) changes the word 27 ns after the previous take in a continuous train, representing 2 ns before issue and 25 ns from issue to arrival. Pauses stretch this count in active cycles. All three gate implementations pass the late random replay at each period.
- Across the 64 data pins, TT mean/peak internal capacitance is 4.053/6.608 fF. The largest corner peak is 6.729 fF. External wire capacitance is extra. At 300 ps maximum input slew, SS data can arrive by 1.214 ns from the previous edge in the strict one-cycle test, or 29.214 ns after issue under the conditional exception. At 400 ps those limits become 1.180 and 29.180 ns. With earliest arrival 200 ps and fastest transition 5 ps, SS hold is just +9.87 ps. Earlier control timing must still be met. These limits do not establish a routed ROM-to-gearbox connection.
- Enlarging the clock-gate groups to 30 registers lowers random TT power to 0.27972 mW. It fails the wider early-arrival SS hold test by 101.83 ps. A single 60-register gate costs 0.27355 mW but violates SS gate output capacitance. Even g15 fails the take capacitance limit with **10 fF on all outputs**. The 5 fF g15 choice preserves the strict screen and all expanded data tests.

## Reproduce

Run `python3 -B test_gear.py` offline. For a fresh run, use the [same tools and external ICsprout55 H7CR cache](../../reduction/phy/README.md), absolute `PDK` and `OR_BIN` paths, then `sh run.sh`. The script leaves logs and temporary netlists outside the project in its printed directory. Replay the summaries with `python3 -B collect.py "$SCRATCH"`. The screens use placed cells, propagated clocks and global-route RC. Only an unconnected clock-balancing pin lacks RC. All activity pins were annotated. Power uses zero-delay gate waveforms with a virtual timing reference after STA. It excludes glitches, clock-phase generation and power integrity effects.
