# Packing nine local result streams into one 65-bit link

[RTL](packer.v) · [Clock activity](activity.csv) · [Power](power.csv) · [Timing](timing.csv) · [Interface checks](window.csv) · [Input loads](sinks.csv)

One 72-word vector costs **865 pJ above idle** in the typical skewed random replay. At one vector every 196 cycles, the 55 nm tree-gated implementation draws **1.261 mW**, including **0.526 mW** of clocked idle. This component holds one vector for serialization. Delayed network traffic can require additional storage.

## Port contract

The first clock edge S captures start and a wait count W of 0–114. Each of nine [fold outputs](../fold/README.md) delivers eight consecutive signed 60-bit values, with first-valid edges independently ranging from S to S+2. Sign extension happens again at the output. Only the low 60 bits of each fold value are needed. Inactive input words hold their last values during replay.

| Event | Clock edges |
|---|---|
| Last possible input write | S+9 |
| Registered valid outputs, lane × 8 + row order | S+10+W through S+81+W |
| Earliest corresponding [hop](../hop/README.md) captures | S+11+W through S+82+W |
| New scheduled start, including W=114 | S+196 |

There is no mid-burst backpressure. The testbench checks sticky faults for missing data by launch, overlapping start, a ninth input and an excessive wait. On fault discard the vector and reset. The controller counts valid words and permits additional gaps until launch. It does not detect a wrong word, unexpected lane order or an upstream arithmetic error. The external scheduler supplies tags and must arrange an available recipient.

## Clock gating and power

Both layouts store 4,320 data bits in flops with one-hot read selection and a registered result. The [first pass](baseline.v) has 288 write gates and four output gates. It draws 1.517 mW while idle and fails slow-corner pin limits at 60 and 100 fF. The revised [tree](packer.v) also gates the clock feeding 18 groups of 16 write gates, uses stronger output drivers and budgets 2.5 ns for output launch. Its global-route cell area is 45,158 µm² versus 43,430 µm². The layout and buffer changes also affect energy.

| Tree at TT, 100 fF per output | mW | pJ per 72-word vector above idle |
|---|---:|---:|
| Clocked idle | 0.5263 | — |
| Random, lanes aligned | 1.2498 | 850.85 |
| Random, skew 0–2 cycles | 1.2614 | 864.53 |
| Skewed, wait 114 | 1.2659 | 869.81 |
| Signed 16-bit synthetic inputs | 1.2463 | 846.68 |
| All zero, valid traffic | 0.7457 | 257.98 |

The [testbench](tb.sv) replays four vectors after warmup, spanning 784 cycles. Multiply the difference from idle in mW by 196 × 6 ns for incremental pJ per vector. Pay idle once per live packer. The VCD shows 40 edges per write-tree root for skewed traffic and 32 for aligned. Each leaf clocks its bank four times. Quiet has no gated edges. Power uses VCD-driven activity after replacing propagated timing clocks with a virtual clock. Every one of 35,630 tree pin activities was annotated. The 12 missing RC drivers are dummy clock outputs. VCDs use zero-delay gates, so real glitches can raise power.

## Timing limits

TT, SS and FF use 1.20 V at 25 °C, 1.08 V at 125 °C and 1.32 V at −40 °C. The [primary screen](packer.sdc) applies 50/20 ps setup/hold uncertainty and 0.20–1.50 ns incoming delays at 50–200 ps transition. The [layout script](layout.sh) overrides output constraints for the tree. Power uses these primary inputs and each independently loaded output. The timing flag in the power table applies to a 2.5 ns output budget.

- With a 100 fF load and a 2.5 ns output budget the tree's SS setup slack is +646 ps. The tightest hold is **+7.4 ps at FF**. Output arrival ranges from 364 to 1,804 ps with a maximum transition of 275 ps. A 1.5 ns output budget misses SS setup by 354 ps.
- A separate screen widens fold data and valid inputs to 2.5 ns with 471 ps max transition, retaining the 0.20 ns minimum and 50 ps min transition. SS setup falls to +257 ps. Even 600 ps gives +233 ps. At 3 ns and 471 ps SS fails by 243 ps.
- The 65-bit hop accepts 0.20–2.50 ns local data with 50–600 ps transition in the isolated screen. At the 200 fF ring load, worst setup across its paths is +177 ps and worst hold is +36 ps. At 3 ns the same SS test misses setup by 323 ps.
- The packer's 549 data and valid inputs load the preceding fold by up to **59.57 fF before external wiring**. Its earlier 5 fF output assumption does not cover this. The 78 local hop inputs, including external tags, reach 27.86 fF before inter-block wiring. The 100 fF output load budgets downstream wire and sink together. Closing each block independently does not establish the linked paths. An integrated clock tree, fold output resizing, placed interconnect, skew and post-route extraction remain necessary.

## Reproduce

Run `sh verify.sh` with Icarus 13 and Python 3.10+ for RTL and CSV checks. The [full run](run.sh) also needs Yosys c12172f, OpenROAD dcf3613 and the [pinned ICsprout55 cache](../../../reader-prototype/digital/README.md). Set `PDK` to its absolute directory and `OR_BIN` to OpenROAD. Optionally set `HOP` to the repaired 65-bit split hop directory containing its ODB and constraints. Otherwise the runner rebuilds it. Run `sh run.sh` here. Each load starts in a fresh OpenROAD process. Results use estimated global-route RC. Logs, vendor data and switching traces stay outside this repository. The five tables can be regenerated from a completed build with `python3 -B collect.py "$SCRATCH"`.
