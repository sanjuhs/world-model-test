# Can stopping the clock get the player below one watt?

[Overview](README.md) · [Clock simulations](phase/restart.csv) · [Gating sweep](gate.csv) · [Draft state](draft.csv) · [KV sharing](cache-study/README.md)

**Clock gating helps, but it does not close the gap with a 55 nm reader.** At 48 groups, one optimistic stop policy saves about 115 mW of projected input on random traffic. That leaves **1.287 W at 112.7 tokens/s** with the 55 nm reader estimates, a small 55 nm ROM read cost and ambitious inference targets. Getting under 1 W still requires a lower-energy reader, storage and compute combination. There are no measured devices in this study.

## Updated system projections

Every row runs the same 4,096 synthetic 512-token responses with bursty 85% conditional acceptance, starting at 2,048 positions. These rows include the delayed draft step, padding to a complete stripe, and one shared read of the old target cache. No time is appended after a reply. The table compares two **different sets of hardware assumptions** at nearly identical throughput.

| Dense model | Groups × 32 | Tokens/s | Mixed-node goals, W | ≥100 tokens/s under 1 W at goals | Gated 55 nm reader and small ROM with target compute, W |
|---|---:|---:|---:|---:|---:|
| 8B | 48 | 112.73 | 0.8905 | 4,072 / 4,096 | 1.246–1.287 |
| 8B | 52 | 121.35 | 0.9488 | 4,096 / 4,096 | 1.331–1.376 |
| 8B | 64 | 146.18 | 1.1200 | 0 | 1.583–1.636 |
| 14B | 96 | 124.36 | 1.5818 | 0 | 2.275–2.355 |

Use [gate.csv](gate.csv) with `sync=serial`. The rate shown is for `goal_aligned`, which retains the original targets of 0.070 pJ/stored bit, 0.080 pJ/raw bit and 1 mW per group before the additional 0.6 mW replica allowance. These goals have no process validation. The last column uses `stop` with 8 ns restart and 0.12915 pJ/stored bit, correlated through random traffic. Its rate is up to 0.003 tokens/s lower. It uses simulated front-end endpoints and a small memory event, with no large-array distribution fee. Both price computation at the [same aggressive goals](sustained.md), including the bridge in the arithmetic budget. Neither is the [full 55 nm projection](README.md). The 48-group candidate would have only 10 mW left if it met all reader and compute goals but spent 0.12915 pJ/bit on ROM.

## A draft step was missing

The [earlier continuous case](sustained.md) counted two draft evaluations on every pass. Suppose the draft consumes X to propose Y and consumes Y to propose Z. If both proposals survive, the target adds a bonus B. The draft has cached X and Y. Before processing B it must also process Z. A rejection of Z leaves Y cached, and a rejection of Y discards that speculative entry. Neither rejection requires the extra evaluation. We charge this work only when another pass follows.

[challenge.py](challenge.py) tracks that state separately for each reply. At the original 85% setting there were 143.17 extra evaluations on average across 199.60 verification passes per reply. Before projection padding, the [144 paired cases](draft.csv) show the following effects.

| 48 groups, dense 8B | Tokens/s | Input W | mJ per output |
|---|---:|---:|---:|
| Original two-step trace, omitted work | 115.27 | 0.891 | 7.729 |
| Separate catch-up pass | 113.15 | 0.890 | 7.868 |
| Process Z and B together | 115.27 | 0.892 | 7.737 |

The separate pass costs an extra draft weight read, KV access, computation, dispatch and background energy. Lower average power here comes from a longer reply. At 64 groups the rate falls from 150.29 to 146.70 tokens/s even before padding. A possible optimization is to process Z and B together with causal masking. The first draft call then reads one fewer old KV entry and appends two, with the same total memory traffic. It pays for both computations at the assumed 512 GMAC/s. In these cases memory is slower than arithmetic. A paired draft kernel with these properties remains to be built. Even this optimistic option gives **149.74 tokens/s at 1.127 W** after padding at 64 groups.

## How much clock time can be removed?

The original 48-group trace averaged 22.252 ms per pass. The wire was moving raw bits for 11.230 ms. At 85% service it needed 13.212 ms, while the compute schedule needed 15.927 ms. For an unbuffered link that is active throughout weight issue, **71.58%** of the pass has to remain clocked, compared with 50.47% filled raw slots. At a steady consumer rate one early continuous burst at 85% service would require at least **15.09 MB of staging per group** to finish before compute, ignoring alignment. The [stream path](stream/README.md) has two 128-bit slots per engine. Buffering or concentrating all compute stalls between stripes would be a different implementation.

The [schedule](gate.py) makes four projection windows per layer, using widths from [the decode model](challenge.py) for QKV, output, gate/up and down. A synthetic output projection absorbs the remaining nominal parameter count. At a boundary the assumed stripe completes three frames per group, or 12,288 weights. Each frame uses 136 body words, one comma and one parity word. This keeps the three-way interleaver aligned. The resulting 8B/48 workload is 13,635 stripes or 8.04225 billion weights. The model stores, transfers and multiplies the padding and charges capacity overhead. Activations for padded positions are assumed free zeros. An actual vocabulary, matrix packing and alignment may change the price.

With serial draft recovery and alignment, we park the front end only during the draft and the attention intervals. Dispatch, activation transfer and miscellaneous work stay clocked. That gives 33 restarts per 8B pass, about 6,587 per reply, and **28.10%** gated time at 8 ns per restart. Both ends must retain state and finish in-flight work within the original dispatch allowance. No queue failure, reset, extra resynchronization word or retry is assumed. Power is integrated over actual simulated time, including every restart. All results include 90% supply efficiency once.

| 8B, 48 groups, random weights and 0.12915 pJ/bit ROM | Input W | Tokens/s | mJ/token |
|---|---:|---:|---:|
| Aligned and always clocked | 1.402 | 112.73 | 12.432 |
| Gate local clocks, 8 ns restart | 1.309 | 112.73 | 11.615 |
| Also stop phase inputs, 8 ns restart | 1.287 | 112.73 | 11.416 |
| Same with 10 µs restart | 1.277 | 111.12 | 11.494 |
| Same with 100 µs restart | 1.202 | 98.45 | 12.205 |

The active fixed reader cost is 8.385 mW/group from [analog idle](analog/idle.csv), [digital idle](idle-eco/idle.csv), [strobe transfer](../reader-recheck/clock/results.csv) and two 0.6 mW phase allowances. Local gating leaves 2.235 mW for the reference, digital leakage, running strobe and phase. Stopping the phase inputs leaves 0.737 mW including a parked 0.285 mW strobe. We credit only the simulated reduction in two delay lines. Other analog leakage, gating logic, a real control loop and lock energy could raise these numbers. The replica fee stays on. The `raw_floor` and `issue_floor` comparisons give away all off-time reader costs and omit padding. Neither is an implementation. Even the former costs 1.175 W on the serial random case.

## What happens on the first edge?

[52 local ngspice 47 runs](phase/restart.csv) used the same [ICsprout55 delay line](phase/taps.py) with 42.7 fF at typical 1.20 V, 27 °C, and 20.8 fF at slow 1.08 V, 125 °C. Eight warm cycles precede 16 ns parked low, then twelve cycles resume. The ideal clock keeps its original amplitude. Twenty picoseconds before the restart window the line supply begins a ramp to a level 1% or 2% above or below nominal. It stays there or returns linearly over 2 or 8 ns. The first input edge crosses half amplitude 500 ps after the ramp ends. We check eleven complete cycles, including the phase 4 to next phase 1 gap, using each tap's instantaneous half-supply threshold.

| Supply experiment | Typical cycles discarded | Slow cycles discarded |
|---|---:|---:|
| Nominal voltage unchanged | 0 | 0 |
| ±1%, restored over 2 ns | 0 | 0 |
| ±2%, restored over 2 ns | 0 | 1 |
| ±1%, restored over 8 ns | 1 | 2 |
| ±2%, restored over 8 ns | 2 | 3 |
| Sustained ±1% or ±2% | Still failing on cycle 11 | Still failing on cycle 11 |

Every retained cycle must have both ≤20 ps maximum spacing error relative to 500 ps and ≤20 ps maximum absolute tap drift from its warm phase. The slow −2% case with 8 ns recovery had a first-cycle shift of 77.08 ps. A 3 ps solver limit and its 1.5 ps repeat agreed on all skip counts and within 0.055 ps on worst errors. The CSV uses −1 if the last cycle failed. Active and parked power integrate signed supply power over 6–14 ns and 22–30 ns. The nominal typical chain drops from 0.5993 mW to roughly 12 nW when its input is held low. The restart energy residual combines the 6 ns after stopping and the 6 ns after restarting, less six steady ns of each state. Supply transients can make it negative. No credit for that residual is taken in the system model.

An 8 ns restart reserves four cycles, one beyond the longest observed transient recovery. It is a sensitivity point only. This circuit has no lock detector, closed-loop recovery, extracted switching noise or realistic power delivery. A sustained shift failed even with extra cycles. A reset is a separate event requiring [related clocks and safe release](bridge-eco/README.md). Do not stop a clock mid-frame or assume that a sampled delay line has certified the end-to-end receiver.

## Rebuild

Use the [existing Python and model dependencies](phase/README.md) and NumPy 2. Run from this directory. Cached device files stay outside the repository.

```sh
python3 -B phase/restart.py --workers 5
python3 -B gate.py
python3 -B draft.py
python3 -B cache-study/cache.py
python3 -B cache-study/tile.py
sh verify.sh
```

[Clock tests](test_gate.py) check all deck hashes, corner behavior, solver convergence, timing and energy accounting. [Draft tests](test_draft.py) check both rejection branches, final-pass handling, a two-pass energy derivation in SI units and the saved rows. The [shared attention experiment](cache-study/README.md) tests a numerical way to avoid rereading the target cache for every position.
