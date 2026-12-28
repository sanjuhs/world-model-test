# Pricing finite activation reads and gated arithmetic

[Player overview](../../../README.md) · [System replay](player.py) · [186 reply scenarios](player.csv) · [Direct decode](direct.csv) · [Timing](timing.csv) · [Gate activity](power.csv) · [Tests](test_player.py)

**An 8B single-sequence decode at 150 tokens/s below 1 W remains unsupported.** Replacing the optimistic arithmetic, reader and ROM costs with results from simulated 55 nm blocks pushes the 153 tokens/s case above 5 W. The largest uncertainty is whether the advanced player and storage can reach their energy goals at the same time. The new logic reduces area and idle power, but there is no measured complete player.

## What changed

The [earlier controller](../controller/README.md) received a bank index from the testbench. The [address sequencer](../address/README.md) now issues finite reads, holds when a full queue cannot take more data and pulses completion on the last accepted request. The [new assignment](../ownership/README.md) changes which weights and input columns each group handles. Each group needs at most two 1,536-byte chunks, so it can use a [single 4 KiB bank](../compact/TIMING.md) instead of eleven. The fill stream still broadcasts all inputs. Only the owners write each word.

The [gated arithmetic engine](../../../stream/clocked/README.md) also changed. It cut typical idle from 5.72 to 1.22 mW and random active power from 10.43 to 8.41 mW. The actual gate-level activity yields 1.443 pJ/MAC above clocked idle, versus the aggressive budget of 0.20 pJ/MAC including other functions. All new 55 nm figures are estimates using public ICsprout55 cells, zero-delay gate waveforms and global-route RC.

## Dense W4 with two draft proposals

| Model | Groups × 32 wires | Aggregate / 5th percentile tokens/s | Design goals | Substitute 55 nm reader and small ROM | Also substitute gated arithmetic and bridge |
|---|---:|---:|---:|---:|---:|
| 8B | 48 | 108.33 / 100.83 | 0.986 W | 1.342–1.382 W | 3.614–3.724 W |
| 8B | 56 | 123.86 / 115.32 | 1.111 W | 1.523–1.568 W | 4.141–4.266 W |
| 8B | 64 | 138.86 / 129.32 | 1.233 W | 1.699–1.749 W | 4.655–4.795 W |
| 8B | 72 | 153.25 / 142.77 | 1.351 W | 1.870–1.926 W | 5.156–5.311 W |
| 8B | 84 | 173.67 / 161.86 | 1.521 W | 2.118–2.182 W | 5.889–6.065 W |
| 14B | 96 | 115.54 / 107.55 | 1.727 W | 2.428–2.502 W | 6.796–7.002 W |

Every row uses the same 4,096 synthetic 512-output replies beginning at a 2,048-token prefix. The [model](../../../challenge.py) assumes 85% conditional acceptance with rejection bursts, 70% compute utilization, three simultaneous positions, a 100M drafter, serial draft-state recovery, one shared target KV read and 90% power conversion. At 48 groups, 3,956 replies reach 100 tokens/s below 1 W at design goals. The remaining 140 miss the speed threshold. None of the 186 cases reaches both 150 tokens/s and 1 W. The 72-group average exceeds 150 but its fifth percentile misses. Real prompts, power peaks and prefill remain untested.

All rows include the same one-bank read controller, SRAM events, Q loading and a provisional network surcharge. The [design goals](../../../targets.md) still require an unverified 0.070 pJ/stored bit, 0.080 pJ/raw bit, 0.20 pJ/weight MAC and 1.6 mW/group including replicas. The reader substitution uses the [prior parked front end](../../../restart.md) with an 8 ns restart and a small 55 nm ROM event at 0.12915 pJ/bit. Ranges use correlated and random weights. The last column also replaces the W4 fee and 0.6 mW/group replica allowance with nine clocked engines and one retimed bridge per group. A bridge distributes one weight stream to three striped engines, each replicated across the three positions. These substitutions retain optimistic attention, KV, drafting, standby and supply assumptions. Additional fanout, final reduction arithmetic and memory for open partial sums remain unverified.

**The change in the 48-group estimate is small, for a specific reason.** With the [eleven-bank path](readpath.v), representative 112 fF Q load and the same network surcharge, estimated input is 1.026 W. The single-bank design falls to 0.986 W. It uses 1.59 instead of 17.54 mm² of local SRAM and writes 668,160 instead of 7,704,576 words per pass. The new total consists of 864.29 mW for the previous workload excluding local activation delivery, 36.13 mW for SRAM and its clock pins, 72.68 mW for control and Q launches, and 12.61 mW for ring traffic. These amounts all include conversion once.

- The controller contributes its clocked quiet power over each reply plus the larger incremental active price from the two relevant random traces. Q energy uses the larger observed rise count per source bit times C × V². Estimated mean loads are [55.83 fF for one bank](../compact/load/README.md) and [111.70 fF for eleven](../controller/loads/README.md), rounded to 56 and 112 fF. The latter uses a related controller's pin map. No SRAM and consumer group were jointly routed.
- Three 32-bit partial sums per row across the ring cost 7.095 GB of byte-hops per second at 48 groups. The 0.20 pJ/bit-hop surcharge applies only to movement beyond the MAC budget. If movement is already covered, the result is 0.973 W. At 0.50 pJ/bit-hop it is 1.005 W. Up to 48 KiB of partials can be open at once. The 14B schedule can leave about 1.85 MB open. These are logical lower bounds on buffering and movement, with no physical network, contention, rounding or buffering charges established.
- The 48-group case has 14.29 mW left at the input, or 0.305 mJ per verification at the rails. Simply widening to 72 groups creates a deficit of 5.28 mJ per verification, more than all target W4 arithmetic at the assumed 0.20 pJ/MAC. Improving only arithmetic would be insufficient. Faster sustained decoding also requires validated draft acceptance, less movement or less work per accepted token.

## Direct decode comparison

The following isolates one change in the [earlier direct estimates](../../../retimed.csv). Replace only the three W4 engines per group, holding the reader, handoff, memory and attention budgets fixed. The four-slot attention proxy is unchanged. The three-position controller belongs to the speculative design and is excluded here. Final activation wiring, physical storage and inference still need validation.

| Model | Required tokens/s | Wires | Prior input W | System input with gated engines, W |
|---|---:|---:|---:|---:|
| 8B | 10 | 256 | 0.868–0.884 | 0.792–0.809 |
| 8B | 10 | 512 | 1.171–1.187 | 0.974–0.991 |
| 8B | 100 | 2,560 | 6.784–6.946 | 6.021–6.189 |
| 8B | 150 | 3,904 | 10.147–10.389 | 8.972–9.223 |
| 14B | 10 | 448 | 1.365–1.393 | 1.231–1.261 |
| 14B | 100 | 4,608 | 11.679–11.963 | 10.283–10.578 |
| 14B | 150 | 7,552 | 18.156–18.582 | 15.762–16.204 |

## Replay and failures

[The testbench](replay.sv) uses 548 cycles of demand captured from the nine-engine RTL. It checks 20 trips of 96 reads, all 7,680 consumed 96-bit words, bank selects, addresses, drain, faults and exactly one completion per nonempty run. It also checks an empty descriptor. Each of four netlists ran all six patterns. The [meter](collect.py) records the middle four trips after twelve warm-up trips. Each active trace contains 49,152 source bits and 98,304 gated rising edges across storage and history register sinks. The gate-level test uses the synchronous memory equivalent. Both RTL configurations were separately checked against the public functional memory model.

The eleven-bank traces are a repeated column for 8B, rotating down-projection columns for 8B, and two rotating schedules for 14B. The name `repeat14` denotes the first 14B case with stride 6 over 10 columns. Compact traces repeat slot zero or switch once after trip 14. The 8B and 14B compact activity samples are paired controls. These short runs exercise circuit behavior, not full-model activation distributions. Unknown unselected initial SRAM buses are tied to zero in the testbench until their first valid response. Every consumed word is independently checked.

| Physical controller | Passing screens out of 15 | TT active random range / idle mW |
|---|---:|---:|
| Eleven banks, 8 sinks per gate | 14 | 3.029–3.085 / 0.446 |
| Eleven banks, 16 sinks per gate | 11 | 2.883–2.940 / 0.292 |
| Single bank before hold repair | 7 | 2.259–2.262 / 0.247 |
| Single bank after hold repair | 15 | 2.301–2.304 / 0.247 |

The [screen](screen.sh) uses the three cell corners in the [earlier timing study](../controller/limits/README.md). Each includes light, nominal, late request, relaxed earliest return and high load. The 11-bank 8-sink variant fails slow heavy load with six pin violations. The 16-sink version also misses slow hold by 3 ps. With 14 ps Q slew and a 100 ps earliest arrival the original compact controller misses slow hold by 75 ps. The revised gate layout meets all 15 conditions with at least 61.8 ps of hold. The separate [compact timing sweep](../compact/TIMING.md) retains the tighter optimization target misses. Minimum path slack across isolated modules cannot certify a common clock tree.

## Reproduce

Use `sh verify.sh` for the two offline RTL tests and system checks. Set `ARCHIVES` to the external pinned [memory archive directory](../views.md) to replay the vendor model. Run `sh run.sh` to rebuild all four physical designs with the [controller toolchain](../controller/README.md) and regenerate the timing, power and system tables. Set `READER_PDK` for the verified external cache and `OR_BIN` for OpenROAD. The [gated engine](../../../stream/clocked/README.md), [address schedules](../address/README.md) and [ownership calculation](../ownership/README.md) have separate reproduction instructions.
