[Model player](../README.md) · [Fast designs](fast.md) · [Power and timing method](method.md) · [All tables](data/) · [Bench](../reader-prototype/bench.md)

# The 8B player at 10, 100 and 150+ tokens/s

**For 150 tokens/s, use the cartridge to load the model once.** Put the high-bandwidth memory and inference chip in the reusable player. A 512-wire, 1 Gb/s per wire reader tops out at 12.05 tokens/s before stalls if the full model crosses it every token. Sharing clocks saves power but leaves that bandwidth unchanged.

**For the one-watt experiment, prototype one clock per 32 lanes.** At 10 tokens/s, the optimized channel gives **0.998 W with correlated weights and 1.077 W with random bytes** including estimated inference, memory and supply losses. The correlated case has just 2.1 mW spare on the rails. A small change in metadata activity pushes it over. The combined timing check also misses setup. **A working sub-watt player has yet to be demonstrated.**

![Comparison of input power by grouping and speed by memory bandwidth](comparison.png)

## Which player to build

| Single-user design | Memory bandwidth available to the scheduler | Peak arithmetic | Mean tokens/s at 2,048 context | At 8,192 |
|---|---:|---:|---:|---:|
| Existing 512-wire transfer every token | 51.2 GB/s link | 0.256 TMAC/s | 10.51 | — |
| Entry player, resident four-bit weights | 576 GB/s | 1.536 TMAC/s | 119.4 | 101.3 |
| Target player, resident four-bit weights | 768 GB/s | 2.048 TMAC/s | 157.0 | 133.5 |
| More margin, resident four-bit weights | 960 GB/s | 3.072 TMAC/s | 196.3 | 168.5 |
| Faster player, resident four-bit weights | 1,152 GB/s | 3.072 TMAC/s | 229.3 | 195.7 |

These are [tile schedule projections](data/devices.csv), with no batch aggregation or prompt processing. The fast cases need different memory hardware and much more power. They assume 70% compute utilization, 2% probability of a one-microsecond stall per tile and enough internal bandwidth for buffering. With the earlier stall assumptions, the 157.0 result drops to 107.6. The [fast design study](fast.md) compares bandwidth, memory packages, three-bit weights, sparsity and speculative decoding. A [separate local benchmark](local/README.md) timed an untrained 8.03B graph on a real GPU.

## What the 55 nm runs changed

The table uses a lighter 1.35 pF path and smaller drivers, with **1.08 V for the analog I/O only**. The 1 GHz digital reader and 250 MHz arithmetic remain at typical 1.20 V. The first row uses the [original shift-register logic](../reader-prototype/digital/README.md). Wider designs use selectively clocked storage. All four rows carry the same 340 Gbit/s useful payload across a projected 512 wires.

| Lanes per clock | Clocks | Reader W, random / correlated | Estimated input W, random / correlated | Digital setup / hold at typical |
|---:|---:|---:|---:|---:|
| 8 | 64 | 0.680 / 0.606 | 1.312 / 1.226 | +49 / +42 ps |
| 16 | 32 | 0.518 / 0.451 | 1.132 / 1.054 | +30 / +32 ps |
| **32** | **16** | **0.468 / 0.400** | **1.077 / 0.998** | **+8 / +12 ps** |
| 64 | 8 | 0.458 / 0.390 | 1.065 / 0.986 | **−104** / +16 ps |

The 32-lane design with the original 3.20 pF load would instead draw **1.463 / 1.296 W** at the same I/O voltage. Shorter routes and a lower-capacitance joint are essential. A second physical double buffer raises the lighter result to **1.161 / 1.082 W**. The [system table](data/system.csv) separates all terms. Values below 1.08 V are extrapolations. A functional replay, a positive pad margin and timing closure are three different tests.

- [104 ngspice runs](analog/README.md) integrated driver and receiver currents including a loaded forwarded clock at each width. Nominal 32- and 64-lane groups lost clock recovery at 0.80 V.
- [Yosys, Icarus and OpenROAD](digital/README.md) checked each width and both patterns at RTL and gate level, then analyzed timing and power. All three wider readers fail at slow 1.08 V, 125 °C.
- [The eight-way W4 × A8 block](compute/README.md) cost 0.528–0.568 pJ per MAC when fully active at the typical corner. A [library comparison of three 55 nm SRAMs](buffer/README.md) added 75.8–124.0 mW for one double buffer.
- [The joined timing screen](data/alignment.csv) gives −7.0 ps of receiver setup margin for 32 lanes at 1.08 V I/O and 200 ps launch skew. The next coupon should test an adjustable clock phase around +50 ps. Its circuitry, cost and margins across corners remain open.

## Before spending on silicon

1. Test one removable 32-lane coupon with an identical fixed reference. Measure capacitance, lane skew, the two supply currents, useful error-free throughput and sensitivity to pressure and wear. Use the [existing measurement protocol](../reader-prototype/measurement/README.md). The FPGA fixture checks throughput and errors. It cannot establish low-voltage ASIC power.
2. In parallel, load a trained 8B model into a reusable high-bandwidth GPU. Require **at least 150 generated tokens/s at the intended context**, then repeat at 8,192 tokens with sustained power and quality checks. Keep prefill, cold load, and generation separate. Use that result to choose the least expensive viable memory width.
3. Before committing to a custom part, characterize the actual I/O, fix slow-corner timing, and model or measure the complete memory and arithmetic data path. The current work combines block simulations, published library values and explicit assumptions. There is no fabricated reader or complete 55 nm inference chip.

[Reproduce and validate](method.md#reproduce) · [Simulation tests](test_system.py) · [Detailed power rows](data/system.csv) · [Speed search](data/resident.csv)
