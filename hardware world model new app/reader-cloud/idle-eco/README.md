# Digital power with the clocks running and no traffic

[System study](../README.md) · [Idle](idle.csv) · [Nine-token replay](nine.csv) · [Reports](logs/)

**Each idle 32-lane group still draws an estimated 2.517 mW for framing and 1.288 mW for the optional checker.** All three digital blocks together cost 3.805 mW per group, or 60.88 mW across 512 lanes, before analog circuits, phase generation and downstream compute. These are simulated 55 nm typical-corner powers at 1.2 V, 25 °C and 500 MHz.

| Block | Idle, mW | Random, 9 tokens/s | Correlated, 9 tokens/s |
|---|---:|---:|---:|
| TX | 1.2521 | 1.5208 | 1.4557 |
| RX | 1.2652 | 1.4830 | 1.4317 |
| Optional checker | 1.2880 | 1.5137 | 1.4901 |

[The idle stimulus](idle.sv) initializes the checker's accumulator before resetting control, releases reset and settles the design. It holds the input at zero with valid low. During the following 2,048 cycles no payload, errors or commit decisions occur. Internal clock trees stay active. Energy per delivered bit is undefined at zero traffic.

[The active replay](nine.sh) expands each existing testbench to nine complete 136-beat bodies in a 4,096-cycle window. At 128 bits per body beat that gives 156,672 bits in 8.192 µs, or 19.125 Gb/s per group. Across 16 groups that supplies 306 Gb/s, equivalent to nine passes per second over 8 billion parameters at 4.25 bits each. The traces use synthetic data and the original traffic seeds. The TX and RX replay uses the [original framing](../digital/README.md) with one comma. The [checker](../digital/check/README.md) has its own surrounding RTL with one additional parity trailer. The three rows are independent component estimates. A system using parity must account for the extra TX and RX traffic too.

For each block and traffic pattern, compare this direct result against 10% idle power plus 90% of the corresponding 10-token/s estimate. The largest difference relative to the direct run is **0.06343%**. That validates this interpolation near the sampled point for these traces. It gives no evidence for ideal clock gating, arbitrary traffic mixtures or measured silicon current.

## Reproduce

Run `python3 -B report.py` here to check all nine power rows, compare the reference replays and verify the archived activity counts. [The VCD audit](clip.py) counts clock edges in each window. [OpenROAD](power.tcl) reads the repaired individual layout databases, estimates global-route parasitics, propagates clocks and applies the gate-level VCDs. Every reported activity pin is annotated.

With the [digital toolchain and external PDK](../digital/README.md) configured, run `sh run.sh` to rebuild all three layouts and replay both tests. To reuse previously built layouts, pass the original digital scratch directory and the optional checker scratch directory as the two arguments to `sh run.sh`. Both modes work on temporary copies and preserve those source databases.
