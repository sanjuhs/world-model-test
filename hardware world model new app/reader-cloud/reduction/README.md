# The cost of collecting the answers

[Updated reader and bridge](handoff/README.md) · [Gate assembly](splice/README.md) · [Project](../README.md) · [History](../PROGRESS.md) · [Power model](system_cost.py) · [All 144 cases](system_cost.csv) · [Energy limits](ceilings.csv) · [Verify](verify.sh)

**The simulated 55 nm blocks are too expensive for 1 W at 100–150 tokens/s.** At 8B and 152.56 tokens/s, the reader, small-ROM event, handoff and local arithmetic substitutions bring projected input to **5.86–5.99 W**, with several other components still at optimistic prices. Cooling, packaging, peak current and real full-model throughput have yet to be tested.

The narrowest apparent success depends on assumptions. At 48 groups the aggressive design projects **107.96 tokens/s and 0.9958 W**. That leaves only 4.22 mW at the input. It requires low storage and arithmetic costs never demonstrated together in this project. Keeping just the new 55 nm data collection hardware and replacing the reader and ROM goals with 55 nm estimates already pushes this design to 1.35–1.39 W.

![Power versus decode rate and sensitivity of replies meeting both targets at 150 tokens per second](tradeoff.png)

## A comparison on the same replies

Each row sizes one player. Power is total projected input averaged over all 4,096 replies, including 90% conversion efficiency. Rates exclude prefill. The two substitution ranges use correlated and random weights. The small 8 ns wake charge in the reader substitution slightly lowers the decode rate, by less than 0.004 tokens/s here. Read [the exact rows](system_cost.csv) for differences at the rounding boundary.

| Dense W4 | Groups × 32 lanes | Mean / fifth percentile tokens/s | Aggressive goals | Replace reader and ROM | Also replace local arithmetic and handoff |
|---|---:|---:|---:|---:|---:|
| 8B | 48 | 107.96 / 100.48 | 0.996 W | 1.353–1.392 W | 4.102–4.196 W |
| 8B | 56 | 123.38 / 114.87 | 1.119 W | 1.531–1.576 W | 4.697–4.805 W |
| 8B | 64 | 138.24 / 128.75 | 1.244 W | 1.710–1.761 W | 5.283–5.404 W |
| 8B | 72 | 152.56 / 142.12 | 1.365 W | 1.884–1.940 W | 5.856–5.989 W |
| 8B | 84 | 172.75 / 161.00 | 1.539 W | 2.136–2.199 W | 6.690–6.841 W |
| 14B | 96 | 114.92 / 106.97 | 1.760 W | 2.461–2.535 W | 7.738–7.914 W |

The [previous design](../activation/storage/issued/README.md) paid a flat rate on 32-bit traffic. We remove it entirely. All columns now pay for one scheduled 65-bit adder and loaded output per group, dedicated single-port SRAM for waits, the activation controller and SRAM, and explicit extra drain time. The first two columns of power allow **0.20 pJ per local weight MAC** for the whole local calculation, including scale, handoff, folding and serialization. They use the 0.6 mW/group local standby allowance. The last column replaces both with nine [engines](../stream/clocked/README.md), one [bridge](../bridge-eco/README.md), nine [local reducers](fold/README.md) and one [serializer](packer/README.md) per group. The [repaired output driver](join/README.md) sees a 100 fF per-wire load. The old 5 fF endpoint failed the slow slew check even at 60 fF. The new local blocks use clocked idle through the whole reply plus incremental activity only during work. All padded trios are charged. A serializer costs 865 pJ per 72-value vector above idle. Both weight distributions use its skewed random activity.

These are **mixed evidence**. The aggressive ROM (0.070 pJ/stored bit) and link (0.080 pJ/raw bit including framing) are [requirements](../targets.md) for a possible new implementation. No 28, 14 or 7 nm process model ran. The substitution uses a small ROM reference at 0.12915 pJ/bit, a parked reader, and typical 55 nm power. Neither that event price nor the static power allowance validates a multi-GB silicon disc. All rows keep assumed KV memory, attention, draft costs and the same [synthetic control flow](../challenge.py). It starts at context 2,048, emits 512 tokens, uses two proposals from a 100M draft with 85% conditional acceptance and bursts of rejection, verifies three positions at 70% arithmetic utilization, reads the target prefix once and serializes draft recovery. A trained draft and target have yet to establish this acceptance rate.

## How much improvement would be enough?

- **Arithmetic is the first obstacle.** In the [isolated dynamic calculation](arithmetic.csv), even exactly one dense pass per output and zero cost for all other components would require 1.472–1.511 W at 100 tokens/s or 2.208–2.266 W at 150 for 8B, at the observed 55 nm energy prices. Multiply 8 billion weights by output rate and 1.656–1.700 pJ per scaled MAC including local sums, then divide by 0.90. The entire system may spend only 0.750 pJ per weight at the rails at 150. This screen applies to these simulated switching patterns and arithmetic choices. It is no universal technology bound.
- **100 tokens/s.** At design goals 3,941 of 4,096 replies finish at 100 or faster under 1 W at 48 groups. Pacing those that finish early to 100 gives 0.939 W overall and the same 155 late replies. At 56 groups there are no late replies and no delayed partials, but 306 replies exceed the paced power budget. More groups have a continuing idle cost. At 14B and 96 groups the same pacing gives 1.577 W.
- **150 tokens/s.** Only 2,853 replies finish in time at 72 groups. At 84 groups 4,088 meet the deadline and **zero** meet both limits. Pacing to 150 gives 1.377 W. With the rest held fixed, even free local MACs cannot close the gap. The three dominant prices together must fall below **42.2%** of their aggressive goals for a 1 W aggregate average, or **34.91%** to meet both targets on at least 95% of replies. At 34%, the corresponding prices are 0.0238 pJ/stored bit, 0.0272 pJ/raw bit and 0.068 pJ/local MAC. This is a requirement, with no process scaling or claim of achievability.
- The [threshold calculation](ceilings.py) runs background power through all added time. For a deadline D, duration t, rail energy E and power B during extra time, remaining rail energy equals 0.9 × max(D,t) − E − B × max(D−t,0), using ms and mJ. Divide by the number of passes and the variable price bundle to get the permitted fractional change. A late reply always fails the joint test. The 95% screen is a design diagnostic. It still allows misses.

## Which clocks actually stop?

The main comparison retains the full quiet cost of local processing and handoff. A separate [stop sensitivity](park.csv) checks a potentially important overcharge. The reader already enters its low-power state outside projection and dispatch periods. The retimed bridge has a 500 MHz capture clock and a separate 166.7 MHz branch. Halting the reader alone does not guarantee that both bridge clocks, nine engines or output registers can stop.

- On the previous 32-bit traffic estimate, parking the bridge and all nine engines during the same gaps, retaining leakage, removes **237.47 mW at 48 groups** and **377.52 mW at 72**. The random case moves from 3.724 to 3.486 W and 5.311 to 4.934 W. The [calculation](park.py) recovers the previous results first. Engine activity uses 47.33% and 44.64% of elapsed time respectively, separate from the 70% issue rate during weight work.
- With the new reduction implementation, also stopping local reducers and packers and including activation fill time gives an optimistic **3.783–3.877 W at 48 groups** and **5.327–5.460 W at 72**. This case assumes dedicated arithmetic, clean stops after drain and no extra restart cost. The shared-compute case leaves the engines running during attention and other non-fill gaps. These are potential changes in architecture. No clock-stop saving is applied to the aggressive goal column.

## Why the network changes the answer

1. **Numeric representation.** The [range tests](precision/README.md) require up to 60 signed bits for each local 512-input sum and 65 for the widest full projection. A 41-bit link can be exact if an offline scale check passes. We use 65 throughout. A [55 nm prefix adder](hop/README.md) consumes 9.377 pJ per merge and 8.347 pJ per injection above 0.0292 mW clocked idle. That includes the assigned 200 fF load per wire, also on the terminal output. Do not add wire energy again. 400 fF fails the slow electrical limits. A 100 ps early input and 50 ps slew also fail hold. The 200 ps early check passes, pending actual inter-node routing.
2. **Schedule.** A trio covers 24 rows × 512 columns per group for three positions. Consecutive groups contribute to a row. Each sends one scalar per 6 ns cycle with one registered hop. Issue every 196 cycles, rounding up 137 / 0.70, and release at cycle 196. The earlier 156-cycle trial is too early even for the [single local path](fold/README.md). The [scheduler](network.py) starts the earliest eligible burst first, ties by row, and never interrupts a burst. Partial final stripes in the synthetic head retain all eight row slots to preserve serializer order. Discard those dummy results. A projection finishes only after the last packet drains. The 138-cycle, offset 156, two-hop-cycle and ideal storage cases in [routes](routes.csv) and [totals](passes.csv) are sensitivity checks.
3. **Storage.** The [forward assignment](order/README.md) permits up to two activation chunks per group, requiring a slot-aware write path and new row descriptors. At 72 groups the reverse of the earlier order costs fewer macros, so the main comparison uses reverse there and forward elsewhere. Direct transfers bypass storage. Reserve 40 cycles before release for capture and 72 for serialization. If the scheduled start exceeds release + 84, spill the local vector. A delayed incoming vector also occupies SRAM. The [allocator](banks/README.md) checks every port and fits three 72-word slots per 256 × 128 macro, with a two-cycle read lead. At 48 groups it needs 42 dedicated macros (1.396 mm²) in addition to 48 activation banks. The nonuniform counts describe specialized hardware for each model and group count. A universal player needs an envelope over supported models.
4. **Energy.** At 48 groups, the earlier components at the updated cadence cost 970.53 mW. Add 0.056 mW for changed fill counts, 0.090 mW for write-through output activity, 3.22 mW for waits and 21.87 mW for the ring. The buffer uses [12.03 pJ per read and 16.29 pJ per write](../activation/storage/views.csv), enabled leakage and 3.4 fF clock pin. Extra Q loading assumes 56 fF per bit and a rise probability of 0.25 for writes as well as buffer reads. These waits need 1,975,296 reads and as many writes per verification. Changing the 200 fF continuous merge activity to the 25%-duty stress price increases projected input from 0.9958 W to 0.9987 W.

## What the tests establish

The [independent schedule checks](checked.csv) cover all 60 priced projection cases, including each group, column, time slot, local and incoming burst, and modulo-4096 tag lifetime. A tag is a timed consistency check. The controller still needs full output identity, especially on the synthetic head with more than 4,096 row blocks. The [ring RTL replay](replay.csv) runs seven complete down projections across 48, 72 and 96 nodes and checks 92,160 signed outputs after 2,457,600 merges using the equivalent integer adder. A smaller 48-node run exercises the prefix implementation. The full-size prefix simulation was stopped for runtime. The RTL harness supplies local operands and scheduled memory data. It checks the ring and queued payloads, while the bank allocator independently checks port usage.

The [end-to-end RTL test](path/README.md) follows one group through a framed reader, handoff, packed activation input, nine scaled engines, nine folds, a serializer and one prefix hop. In 99 runs it checked 28,512 outputs at each of the last three stages. Random and correlated inputs can meet slots 196 and 280. The directed 69-escape case first reaches the hop at slot 197 and fails the normal schedule despite fitting wire capacity. This test omits the parity trailer and uses a one-cycle memory model. The price model charges a trailer but assumes no escape expansion. Preflight each cartridge and account for phase before accepting this schedule.

The missing integration includes actual output writeback and destination contention, calendar logic, error recovery, buffer read steering, accurate local wire loads and simultaneous timing across the chain. Active power assumes typical library tables and zero-delay activity. Detailed-route RC, glitches, joint skew, voltage droop, process variation and removable-contact reliability are open. No silicon measurement, training or model quality benchmark took place.

## Reproduce

Run `sh verify.sh` here for offline unit tests and RTL replay. Use Python 3.12 with NumPy and Icarus Verilog. The physical subdirectories give the OpenROAD, Yosys, clock, library and gate activity procedures. Their build directories and external process files stay outside this project.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 network.py
python3 check_network.py --save
python3 order/sweep.py
python3 banks/allocate.py
python3 replay.py --save
python3 path/run.py
python3 system_cost.py
python3 ceilings.py
python3 park.py
python3 chart.py
sh verify.sh
```

The chart needs Matplotlib. The [player API](../activation/storage/issued/player.py) now exposes optional per-reply rails and durations. Its previous tables are unchanged.
