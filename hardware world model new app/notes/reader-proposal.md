[Gallery](../README.md) · [Player architecture](player.md) · [Bandwidth arithmetic](capacity-and-bandwidth.md)

# Can a passive model cartridge leave room for inference under 1 W?

**Proposal before simulation.** "Passive" here means storage-only. The disc still draws power for ROM sensing, addressing and transmission. The question is whether moving every weight through a removable joint costs less than the power left over after inference and memory access.

## A budget to try to falsify

Assume batch-one dense autoregressive decode, one complete read per token, no weight reuse across tokens and decimal units. Ignore scales, padding and protocol traffic in this first bound. A model with N billion parameters at four bits needs 0.5 × N GB per token. Prefill and idle time are separate workloads.

| Model | GB/token | GB/s at 5 tokens/s | At 10 | At 20 |
|---|---:|---:|---:|---:|
| 1B | 0.5 | 2.5 | 5 | 10 |
| 3B | 1.5 | 7.5 | 15 | 30 |
| 8B | 4 | 20 | 40 | 80 |

For 8B at 10 tokens/s the traffic is 320 billion useful bits/s. Assume for this point alone that an integrated design costs 0.5 W, or 50 mJ/token. This hypothetical reference already pays for local delivery, ROM reads, arithmetic, clocks, writable memory, KV traffic and other common costs. Add only the **net difference** for remote weight delivery. Subtract displaced local traffic. Include both endpoints, serialization, buffering, signaling, the joint and power overhead.

| Extra pJ per useful weight bit | Extra W | Total W | Total mJ/token |
|---:|---:|---:|---:|
| 0.5 | 0.16 | 0.66 | 66 |
| 1 | 0.32 | 0.82 | 82 |
| 2 | 0.64 | 1.14 | 114 |
| 5 | 1.60 | 2.10 | 210 |

The remaining 0.5 W gives **1.5625 pJ/bit at equality**. Staying under 1 W requires less. If bits increase or fixed link power consumes part of the allowance, the per-bit ceiling falls. At other rates model fixed watts and dynamic joules/token separately. A 0.5 W reference at 10 tokens/s cannot establish the same power and the same energy per token at 20.

[Nishi et al.](https://research.nvidia.com/publication/2024-04_0190-pjbit-252-gbswire-inverter-based-ac-coupled-transceiver-short-reach-die) reported 0.190 pJ/bit on a 1.2 mm on-chip channel in 5 nm silicon. That result gives context for a very short link. It cannot price a socket, return path or receiver in this player.

## Compare three eight-lane fixtures

Keep the same source, destination, bit order, rail boundaries and verified workload. Use an FPGA replay engine with counters and a known expected stream. Test both random bits and a repeated, correlated sequence of packed four-bit weights.

| Fixture | Path | Comparison |
|---|---|---|
| A | Local reference with equivalent sink work | Reference for displaced delivery |
| B | Fixed interconnect with driver, receiving electronics and matched board route | B − A estimates the cost of leaving the local path |
| C | Same endpoints and route with a removable contact pair | C − B isolates the joint and its layout change. C − A estimates all extra delivery cost |

Eight of 512 lanes carry 5 Gbit/s of useful weights at the target, 625 Mbit/s each. The pro-rata incremental ceiling is **7.8125 mW per slice** before shared costs. At 1 Gbit/s raw per lane and 80% framing efficiency, 6.4 Gbit/s is available at continuous activity. Use the actual duty cycle. Test metadata, stalls, speed and link energy separately. A single slice cannot reveal full-array supply noise, simultaneous switching or force.

1. Obtain driver/receiver IBIS models, the actual stack-up and connector S-parameters with returns and neighboring lanes. Sweep load, slew, sample phase and crosstalk. A lumped model can prioritize experiments but cannot establish a bit error ratio.
2. Replay identical payloads. Integrate rail voltage times current at **both** ends, include any shared clocks once and divide by unique verified useful bits. Keep framing, retries and failed work in the numerator. Report idle, incremental and total power, uncertainty and error counts. Compare matched rates and intervals. FPGA fabric power is a fixture cost, not an ASIC estimate.
3. Vary pressure, alignment, temperature, contamination and insertion cycles. Inspect timing and voltage margins as well as drift in resistance. Repeat with neighboring lanes switching and with groups of slices.
4. For independent errors at fixed conditions, the one-sided 95% upper bound after zero observed errors in n trials is `1 − 0.05^(1/n)`. [Keysight's zero-error example](https://www.keysight.com/blogs/en/tech/2019/03/10/ber-is-it-bit-error-rate-or-bit-error-ratio) gives about **3 × 10¹² error-free bits per lane** for a bound below 10⁻¹². At 1 Gbit/s continuously checked that takes about 3,000 seconds, or 50 minutes, with lanes tested concurrently. This is a per-lane screen. Correlated faults, lower duty and simultaneous confidence across all lanes require more work.

Advance the design only if it sustains the verified payload with timing headroom and the upper uncertainty bound for C − A plus allocated shared costs fits the budget. If C − B is small but C − A is large, prioritize the electronics or avoid repeated transfers before redesigning the contacts.
