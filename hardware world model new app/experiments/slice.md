[Experiment index](README.md) · [Original reader proposal](../notes/reader-proposal.md) · [Code](slice.py) · [Tests](test_slice.py)

# How much of the eight-lane budget could the contacts consume?

**The nominal simulation leaves 4.25 mW for other electronics and shared costs** on random traffic. Of the 3.56 mW extra signal power, 1.19 mW comes from adding the removable joint to an otherwise fixed path. The extra wiring and framing account for the rest. All loads are hypothetical. No connector, PCB stack-up, transceiver or physical measurements were supplied.

![Simulated worst timing margin by wire rate and extra signal power by load, swing and traffic](figures/slice.png)

## Compare the same payload three ways

The original 8B target requires 320 Gb/s of weight payload. One of 64 eight-lane slices must deliver **5 Gb/s** under a pro-rata **7.8125 mW** incremental ceiling, assuming 0.5 W is available across the array. This first calculation excludes model metadata. With 6.25% extra data, a slice has to deliver 5.3125 Gb/s and that same 0.5 W allowance buys 1.471 pJ per payload bit. The [system experiment](README.md) derives a different allowance from individual component costs.

At 1 Gb/s per wire with 80% framing efficiency, full activity carries 6.4 Gb/s of payload. The weight-only target needs 78.125% duty. The target column assumes long bursts, idle wires held static and negligible restart cost. Full activity is the average over a continuous burst. Neither value describes the instantaneous current during an edge.

| Synthetic traffic | A local | B fixed | C removable | C − B | C − A | C − A at target | C − A full | Room at target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random bytes | 0.043 | 0.519 | 0.756 | 0.237 | 0.713 | 3.564 mW | 4.562 mW | 4.248 mW |
| Correlated 4-bit | 0.030 | 0.389 | 0.567 | 0.178 | 0.537 | 2.687 mW | 3.439 mW | 5.126 mW |

The five energy columns are pJ per verified payload bit. Multiply pJ/bit by Gb/s to get mW. C − A already includes C − B. The nominal random trace leaves **0.850 pJ/bit** for all additional costs under this allowance. These include transmitter logic, serialization, clock distribution, termination if used, receiver circuitry, buffering and conversion losses. The solver models only ideal source work on the signal network, including its capacitive receiver load. Base ROM reads, arithmetic, local delivery and KV traffic belong in the common reference. Replace the signal part of a link estimate with these results to avoid counting it twice.

## Inputs and timing screen

All eight lines have equal series R and L, a shunt capacitance to an ideal return and capacitive coupling to each immediate neighbor. The outer lines each have one neighbor. An ideal two-level source drives a series resistance. The receiver is high impedance, with no parallel termination or DC current. Only the source resistance and network shape the edges.

| Path | Drive Ω | Added series Ω | Total L per line | Ground load per line | C per neighboring pair | Swing |
|---|---:|---:|---:|---:|---:|---:|
| A · local proxy | 45 | 0.05 | 0.10 nH | 0.25 pF | 0.01 pF | 0.8 V |
| B · fixed | 45 | 0.20 | 0.90 nH | 2.20 pF | 0.12 pF | 0.8 V |
| C · B plus spring contact | 45 | 0.30 | 2.00 nH | 3.20 pF | 0.18 pF | 0.8 V |

The sweep covers 11 configurations, nine raw rates from 0.5 to 4 Gb/s per lane, two traces and three paths. A stays local. Changes in swing and drive affect both external paths. Other changes affect only the joint, with all input values recorded per row. The combined stress case uses 65 Ω drive and adds 1 Ω, 2.8 nH, 3.5 pF to ground and 0.35 pF per adjacent pair to the fixed path.

Each repeated trace holds 1,024 bytes per lane, **65,536 payload bits** per cycle. B and C add a synthetic 0,1 prefix before each byte, reaching 81,920 wire bits per cycle. A carries unframed data at 80% of the wire rate, matching elapsed time. The source uses seed 120512. One trace samples uniform bytes. The second uses independent Gaussian AR(1) sequences per lane, coefficient 0.84, scaled by two and rounded to signed four-bit values with saturation. Two values pack into each byte, earlier value in the low nibble, two's complement, least significant bit first. The framed rising-edge fractions are 27.55% and 20.81%. Real weights, data scrambling or other framing can change that ranking.

Two checks answer different questions.

1. **Trace replay.** Sample each wire halfway through every unit interval (UI, one wire bit time). Compare against a threshold at half swing. Reject the entire cycle for verified-energy reporting if any symbol, including a header, is wrong. Offered energy stays visible even for failures.
2. **Timing guard.** For each phase, solve the worst high and low across all lanes and arbitrary binary histories, even ones that violate framing. Require every possible zero to be at most 30% of swing and every one at least 70%, sampled from 0.40 through 0.60 UI in 0.01 UI steps. Margin is the smallest slack to either threshold. Negative values fail this engineering screen even if both finite traces decode correctly.

| Raw per wire | Fixed guard | Removable guard | Added joint load at zero guard |
|---:|---:|---:|---:|
| 1 Gb/s | +223 mV | +191 mV | 4.50 pF |
| 1.5 Gb/s | +173 mV | +80 mV | 1.97 pF |
| 2 Gb/s | +105 mV | −36 mV | 0.64 pF |

The guard columns use nominal values. The last column solves for the added shunt capacitance alone, keeping the other C-path inputs unchanged. These crossings apply only to this circuit and sampling rule. At 2 Gb/s the nominal C path decodes both traces at center, yet misses the guard. At 1 Gb/s a +3.5 pF joint leaves just +48 mV and consumes 6.23 mW of extra random-traffic signal power. The combined stress case fails at −141 mV. A 0.6 V swing cuts nominal random signal overhead to 1.91 mW but reduces absolute guard to +143 mV. Check receiver sensitivity before choosing a lower swing.

## Numerical method and checks

Let **C** be the physical capacitance matrix, with the adjacent-pair capacitance multiplying the chain graph Laplacian. The linear equations are

```
C dv/dt = i
L di/dt = u − R i − v
```

R includes drive and path resistance. With pF, pH and ps, capacitance times resistance gives ps and capacitance times inductance gives ps². Diagonalizing C yields eight independent second-order step responses. The code evaluates the two characteristic roots or their repeated-root limit. It differences successive step samples to obtain pulse taps for 80 wire intervals and checks the last three step samples against unity to 10⁻¹². Circular convolution produces periodic steady-state voltage, avoiding a free initial charge. For a forced zero, summing all positive taps except the forced bit gives the largest possible zero. Complementing every bit gives the smallest possible one.

Within one UI, the source vector **u** stays constant. Its net work in pJ is `uᵀ C (v_end − v_start)`. Summing this across the period accounts for neighbor switching, finite settling and energy returned to an ideal source. Periodic storage has zero net change. The tests compare against independent adaptive integration of source current and resistive loss in physical coordinates. They also check settled common and opposite switching, critical damping, the worst-case history, trace reconstruction, failed delivery, load crossings and target-power arithmetic.

## Reproduce and inspect

Run in this directory using the [experiment environment](README.md).

```sh
python slice.py
python -m unittest -v test_slice
```

- [Input bytes](data/slice_payloads.csv) for deterministic fixture replay and [all 594 path evaluations](data/slice_paths.csv) with assumptions and center decisions.
- [Matched differences and power](data/slice_pairs.csv) for 198 cases. Blank target fields indicate insufficient raw capacity or an incorrect trace. Check the guard flags separately before interpreting any power result.
- [Nominal phase sweep](data/slice_phase.csv) and [load crossings](data/slice_limits.csv) for the guard criterion. A zero-margin crossing includes no operating reserve.

## Bench decision

Test the hypothesis that the fixed path dominates the incremental signal cost at 1 Gb/s. Start with matched fixed and removable coupons at 0.8 V and replay both archived payloads. Under the weight-only budget the nominal random case can tolerate less than 4.25 mW of additional shared and endpoint overhead per slice. Reject a design that exceeds the total incremental ceiling, misses verified throughput or fails the timing guard.

Replace the ideal inputs with actual IBIS models and measured multiport S-parameters before using the crossings for layout. The lumped approximation omits flight time, reflections along traces, nonlinear clamps, supply bounce, mutual inductance, jitter, skew, noise and variable return paths. The solver cannot establish a bit error ratio. Follow the [two-rail bench protocol, wear checks and per-lane confidence calculation](../notes/reader-proposal.md) and repeat with multiple slices switching together.
