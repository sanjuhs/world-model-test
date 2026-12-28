# Eight-way integer dot product at 55 nm

[Optimization study](../README.md) · [Power](results/power.csv) · [Timing](results/timing.csv) · [Scaling](results/scale.csv) · [Verification](results/verification.csv)

**One engine sustains eight signed multiply-accumulates per 4 ns cycle in the typical timing model.** That gives 2 GMAC/s and an estimated **0.528–0.568 pJ/MAC** for the two continuous replays. Slow, hot timing fails. These numbers cover a globally routed arithmetic block, with no fabricated device or complete inference engine.

| Typical, 1.20 V, 25 °C | Average mW | Gross pJ/MAC |
| --- | ---: | ---: |
| Random weights | 1.1361 | 0.5680 |
| Correlated four-bit weights | 1.0566 | 0.5283 |
| Idle, clock running and operands held | 0.2383 | Undefined |

These are averages at peak throughput and during a quiet replay. Instantaneous peak current is unknown. The active totals already include the local clock tree, cell internal power, net switching and leakage. For a fraction `u` of active cycles, an approximate engine budget is `u × active + (1 − u) × idle` if operands stay still while stalled. Fluctuating invalid inputs can cost more because arithmetic and partial sum registers keep running. Avoid charging another general MAC coefficient or a second idle term for this block.

## What ran

[dot.v](dot.v) multiplies eight signed 4-bit weights by eight signed 8-bit activations. Two 14-bit partial sums enter a 24-bit running accumulator on the next clock. A new row can follow without a gap. One MAC counts one product and its contribution to the sum. A worst-case 4,096-element row reaches +4,194,304, one beyond the positive limit of signed 23-bit arithmetic.

[vectors.py](vectors.py) takes the [existing lane bytes](../../experiments/data/slice_payloads.csv) in order, low nibbles then high nibbles. The correlated case uses the quantized rows. Both runs use the **same** seeded sequence of uniformly distributed signed 8-bit activations. Only weights change between trials. This isolates weight activity and leaves actual model distributions, activation reuse and broadcast power open.

[The scoreboard](tb.sv) compares every running result with an independent Python integer calculation across four 4,096-weight rows. It also tests reset, row starts, invalid beats, negative products and the positive limit. Both RTL and the resized gate netlist passed three runs each. After warmup, the active traces contain 2,048 cycles and 16,384 MACs each. The idle trace holds operands at zero. A gate simulation with the PDK’s functional cell models supplied all 6,781 pin activities for each power estimate. Zero-delay simulation misses physical glitch timing.

**Where the scales go.** The [decode model](../../experiments/method.md) allows one 16-bit scale per 64 weights. The RTL emits unscaled cumulative sums. A downstream unit could sample every eighth output, subtract the previous sample (zero at row start), multiply that 64-element subtotal by its scale and accumulate scaled subtotals. The [software test](test_dot.py) checks the identity against per-beat scaling using synthetic dyadic factors. The scale fetch, subtraction, floating-point or fixed-point scale unit, precision management and final scaled reduction are absent from the hardware cost. Applying a single scale to the whole raw row would be incorrect with varying scales.

## Timing and physical boundary

[Yosys mapping](synth.ys) yielded 1,913 cells including 55 registers and 4,081.28 µm² of cell area. [OpenROAD](route.tcl) placed the design, inserted the clock tree and estimated global-route parasitics. Initial typical setup slack was −60 ps. An [incremental repair](repair.tcl) resized cells for loading and timing. Final cell area was about **4,111 µm²**, 33% utilization in a 112 × 112 µm core inside a 120 × 120 µm floorplan. Arithmetic replication uses cell area only.

| Library and condition | Setup ns | Hold ns | Slew or capacitance pin violations |
| --- | ---: | ---: | ---: |
| Typical 1.20 V, 25 °C | +0.1293 | +0.0397 | 0 |
| Fast 1.32 V, −40 °C | +1.5026 | +0.1042 | 0 |
| Slow 1.08 V, 125 °C | −3.8427 | −0.1081 | 110 |

[OpenSTA reports](results/logs/) use propagated clocks, [specified input and output delays](dot.sdc), 5 fF output loads and the same estimated global wire RC for all three corners. Three unloaded clock-balancing outputs lacked parasitics. Their input loads remain. The slow corner's power describes attempted switching only. A lower clock rate alone cannot repair hold and loading failures. Detailed routing, extracted parasitics, voltage drops and signoff are still needed.

## Compute-only projection for dense 8B decode

Assume one MAC per parameter, all engines continuously fed, no reductions between engines and no extra cycles. At 250 MHz each engine consumes 32 weight bits and 64 activation bits per cycle. That is 8 Gb/s and 16 Gb/s respectively before any activation sharing, framing or metadata.

| Tokens/s target | GMAC/s | Engines | Summed cell mm² | Random mW | Correlated mW |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 80 | 40 | 0.1644 | 45.44 | 42.26 |
| 100 | 800 | 400 | 1.6444 | 454.43 | 422.63 |
| 150 | 1,200 | 600 | 2.4666 | 681.65 | 633.94 |

These are minimum engine counts at perfect utilization. The projection excludes memory, external data drivers, global distribution, scale processing, attention, cache, nonlinear operations, scheduling and supply conversion. It does not establish any end-to-end token rate.

## Reproduce

From this directory run the quick checks, then the full implementation if desired.

```sh
python3 -B -m unittest test_dot -v
./run.sh
```

Use Python 3.10+, Icarus 13, Yosys 0.68+post and OpenROAD with embedded OpenSTA as in the [reader flow](../../reader-prototype/digital/README.md). The same [pinned PDK fetcher](../../reader-prototype/digital/fetch_pdk.py) verifies the ICsprout55 7-track RVT libraries and both LEFs. Set `READER_PDK` to an external cache, `OR_BIN` to OpenROAD and optionally `DOT_RESULTS` to another absolute output directory. The [runner](run.sh) keeps netlists, waveforms and libraries outside the checkout. It removes signed qualifiers only after technology mapping to accommodate the structural Verilog reader. Arithmetic sign behavior is checked again at the gate level. [collect.py](collect.py) checks waveform durations, activity coverage, power arithmetic and scoreboard exits before exporting the tables and compact logs.
