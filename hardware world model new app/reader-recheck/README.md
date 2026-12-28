# Split-supply 55 nm reader and the 150-token/s goal

[Model player](../README.md) · [Power by rail](reader.csv) · [Timing screens](screen.csv) · [Full assumptions](system.csv) · [Schedule sweep](speed.csv) · [14B and flash](../reader-14b/README.md)

**A 0.30 V link with a separately powered receiver changes the 10-token/s answer.** For 8B dense W4 at 2,048 context, the new reader projects to **120–129 mW**. With the previous inference scenario and one buffer pair, the input estimate falls to **0.687–0.700 W**. Component simulations and short transfers support a bench test. The complete chip remains unverified.

**At 150 tokens/s, the same dense 8B design misses one watt.** With a sufficiently wide bus the projected reader alone costs 1.35–1.48 W. One SRAM write and read of every weight adds another 1.13 W. A smaller process for the ROM alone cannot remove these costs.

![Reader power at 10 tokens per second and modeled throughput versus wire count](study.png)

## What changed in the new circuit

The first design drove the pad and receiver from the same supply. Its 0.80 V failures only tested that circuit. Separate gate drive and wire supplies let the line charge from 0.30 V while the input pair and latch retain their core voltage. The receiver now uses alternating PMOS-input regenerative comparators and a latch per phase. The clock travels on a separate low-swing differential pair. Reducing swing also reduces noise margin. Settling time depends on drive current and receiver timing.

| At 340 Gbit/s useful, projected 512 data wires | Correlated | Random | Main differences |
|---|---:|---:|---|
| [Initial eight-wire SDR groups](../reader-prototype/combined.csv) | 1.155 W | 1.318 W | 1.20 V, 3.2 pF, two header bits per byte |
| [Previous 32-wire SDR groups](../reader-optimization/data/system.csv) | 0.400 W | 0.468 W | 1.08 V I/O, reduced driver, 1.35 pF |
| [New 32-wire DDR groups](reader.csv) | 0.120 W | 0.129 W | 0.30 V I/O, 0.8 pF, two-rate datapath, prescheduled bursts |

The roughly tenfold reduction from the first reader combines changes in circuit, protocol, load, clock sharing and sampling. The reduction versus the finished 32-wire baseline is 70–72%. Equal mean payload does not make these controlled tests of a single change. The new transistor simulations use short synthetic words. The old digital hold-buffer aborts were intermediate runs. The [finished prior study](../reader-optimization/digital/README.md) had positive typical setup and hold for 16 and 32 lanes.

- **[Data and serializer](analog/README.md).** Two coupled lines, NMOS push-pull output, alternating clocked sense amplifiers and full-rail holding stages. The 80 saved data cases cover driver sizes, loading, voltage, skew and reference offset. A wire with probability 0.5 of changing has about 0.25 rising transitions per bit in steady state. The ideal source pays C × V² per rise. A switching count alone misses driver, sampler, reference and clock energy.
- **[Forwarded clock and combined SPICE tests](clock/README.md).** 90 clock cases and 66 joined cases, including deliberate failures. The 32-lane clock costs about 9.3 mW across the projected 512 wires at 1 Gb/s, and 14.5 mW at 2 Gb/s. A clock for 64 wires reduces that term further but the 64-lane digital layout missed typical 2 Gb/s timing. Select and sampling phase generation remain open.
- **[Yosys, Icarus and OpenROAD](digital/README.md).** 16, 32 and 64 data wires per group, with a 32-lane control and an additional layout repaired for slow timing. The repaired 32-lane logic draws 4.912 mW at 21.25 Gbit/s random payload, down from 12.424 mW. This saves about 60%. Clocked idle power in the older implementation was a floor with clocks running. The experiment could not establish how much was avoidable.
- **[Coding and gate cost](coding/README.md).** The quoted toggle fractions reproduce. A 01 marker guarantees one internal transition. The boundary transitions depend on adjacent data. A sync word per 64 payload words gives 98.46% efficiency, a 23.08% gain over 80%. On 1,024 correlated bits Gray bitplanes saved 7.54 fJ/bit of simulated data energy. The pre-layout decoder adds 18.05 fJ/bit, assuming sufficient parallelism. The main estimate uses raw data. Bus inversion also needs a flag path. Charge recycling has no credit.

## What ran at each rate

The [repaired digital core](digital/eco.csv) has global-route parasitics. The [joined simulations](clock/handoff.csv) use two explicit adjacent wires, the clock load for 32 wires and the measured timing range from the simulated logic. The same nominal 207 ps select delay and 250 ps phase adjustment were used on the light load below. The latest and earliest input pairs were tested separately. The analog and digital blocks were not simulated together as a complete chip.

| Per wire | Typical digital setup / hold | Slow digital setup / hold | Joined link |
|---|---:|---:|---|
| 1 Gb/s | +1,047 / +107 ps | +194 / +15 ps | Both launch extremes passed typical and slow screens |
| 2 Gb/s | +47 / +107 ps | −806 / +15 ps | Typical passed with only 20 ps RX hold margin. Slow digital failed |
| 3 Gb/s | −286 / +107 ps | −1,139 / +15 ps | At the tested phase, 4 and 18 errors per 128 bits at typical |

Typical digital uses 1.20 V at 25 °C and analog uses 27 °C. The slow comparison uses 1.08 V at 125 °C in both. At 2 Gb/s the full clock and data circuits with the late arrival consume 114 fJ/bit random at 0.8 pF and 221 fJ/bit at 3.2 pF. This excludes the digital core. Both pass with the selected timing. At 300 ps phase, direct select with the late launch corrupts 18 bits. Delaying select recovers them. Timing distributions, jitter, rail drop and pad loading could easily use the remaining margin.

## The one-watt test

The 8B case uses four bits plus one 16-bit scale per 64 weights. At 10 tokens/s this is 42.5 GB/s. The new fixed digital schedule sends 425 words in 640 slots at 1 Gb/s per wire. Each word carries eight bits per wire, giving 340 Gbit/s. There is no in-band marker in this prearranged schedule. This is a power replay. The high-speed architecture sweep reserves 1/65 of bandwidth for sync. Acquisition, training, error checks and retries are extra.

**Service must burst around compute pauses.** The [target schedule](target.csv) reuses the earlier 128 dot engines, 70% utilization, 32 GB/s KV service, 2 µs group barriers and 10% probability of a 4 µs tile stall. Over 128 traces, a source that delivers on demand after 10 ns startup per tile and one player buffer pair sustain 12.57 tokens/s at 2k with 64/65 framing. At 8k this falls to 9.55. A uniform 425/640 rate limit, even during dense groups, misses 10 at both contexts. The estimate assumes active slots can move into the weight phases, with idle time concentrated during attention and between tokens. It does not implement that scheduler. Substituting the continuous 1 Gb/s reader power throughout as a stress test raises 0.687–0.700 W to 0.704–0.722 W.

For random payload the [new rail breakdown](reader.csv) includes **78.59 mW** for digital logic and **50.36 mW** for all simulated analog rails. Only **9.58 mW** of that analog budget is the low-voltage data output rail. Lowering that rail again has diminishing returns. The calculation combines an active 119.70 fJ/bit and a clocked-zero 56.19 fJ/raw slot in the ratio 425:215, multiplied by 512 billion slots/s. It charges the forwarded clock once. The transition between the two traffic regimes is omitted.

[Full scenario](system.csv) replaces only the earlier reader. The other terms come from the [previous inference budget](../reader-optimization/budget.py), [W4 × A8 engine](../reader-optimization/compute/README.md) and [SRAM compiler comparison](../reader-optimization/buffer/README.md).

| 8B at 10 tokens/s | Random, mW at the rails |
|---|---:|
| Reader, including both endpoints | 128.95 |
| 128 arithmetic blocks with 40 active equivalents | 66.41 |
| Attention and FP16 KV path, scenario costs | 96.68 |
| ROM path allowance at 0.30 pJ/bit | 102.00 |
| One 256 × 128 macro-based double buffer | 75.77 |
| Miscellaneous, common and reserve | 30 + 80 + 50 |
| **Total rails** | **629.81** |
| **Input at 90% conversion** | **699.79** |

The 50 mW reserve is an assumption. Real bias, phase tracking, distribution, regulators, ROM leakage and banking, the scale arithmetic, attention, nonlinear functions and partial sums need characterization. With the above assumptions there is 270 mW of additional core-rail headroom, only about 65 nW per KiB if assigned entirely to unbudgeted 4.25 GB storage leakage. Multiplying the [small ROM example](../reader-prototype/rom/README.md) by 64 gives only 1 MiB of storage. It cannot establish 4.25 GB energy. A second buffer raises the input to 0.784 W. With two buffers, a 1.0 pJ/bit ROM allowance and 25% net efficiency on the 0.30 V rail, the input rises to 1.080 W. The low-voltage subset is included once. The scenarios do not bound real hardware.

## Reaching 100–150 tokens/s

At 2 Gb/s each, 512 wires deliver **126.03 GB/s** after 64/65 framing. Even without stalls the 8B limit is 29.65 tokens/s and the 14B limit is 16.95. The raw 8B minimum for 150 is 2,590 data wires. A proposed 2,048 × 2.5 Gb/s array delivers 630.15 GB/s after sync, below 637.5 GB/s. Wider designs need clock pairs, returns, power, alignment and spares in addition to the data count.

[1,296 schedule cases](speed.csv) simulate 128 independent interruption traces each. The 8B workload uses 32 layers with 40M, 30M and 180M weight groups. The [14B workload](../reader-14b/README.md) has 13.991B active projection weights. Two buffers per pipeline boundary overlap tiles of up to 2²⁰ weights through the source, link and MAC stages. The source uses 512 banks × 32 B at 200 MHz with 65% utilization. The model charges 2 µs per group barrier and a 2% chance of 1 µs interruption per tile. FP16 KV transfers use a separate 1,536 GB/s path and overlap attention arithmetic. Compute utilization is 70%. Those resources are assumptions. A wider buffer fabric is required at high speed.

| Model and verification | Data wires at 2 Gb/s | Peak TMAC/s | Tokens/s at 2k | At 8k |
|---|---:|---:|---:|---:|
| 8B, ordinary | 512 | 3.072 | 29.1 | 28.5 |
| 8B, ordinary | 2,048 | 3.072 | 110.1 | 101.7 |
| 8B, ordinary | 3,072 | 3.072 | 159.3 | 142.4 |
| 8B, two proposals | 1,536 | 6.144 | 168.0 | 154.7 |
| 14B, ordinary | 4,096 | 5.120 | 119.0 | 108.1 |
| 14B, ordinary | 6,144 | 5.120 | 168.0 | 147.2 |
| 14B, two proposals | 3,072 | 6.144 | 177.0 | 151.2 |

[Speculative verification](https://proceedings.mlr.press/v202/leviathan23a.html) assumes 0.5 ms per draft position, a single weight pass and one KV read, with each position charged its arithmetic. For k proposals the mean outputs per pass are 1 + p + … + pᵏ under constant conditional acceptance p. Two proposals at 70% yield 2.19 outputs per pass, including the correction or bonus. Four proposals on 512 wires yield 75.4 tokens/s at 70%, 100.8 at 85% and 123.0 at 95% in the 8B 2k scenario. These are conditional projections. No draft model acceptance was measured.

**Speed and energy must pass separately.** [Fast cost sensitivities](fast_cost.csv) charge continuous typical DDR energy per raw bit, framing, fully utilized MAC energy, and one SRAM write/read per useful bit. For dense 8B at 150 tokens/s the subtotal is 3.11–3.29 W, rising to 5.45–5.76 W for 14B. These exclude ROM, KV, orchestration, reference and phase generation, scaling, non-ideal utilization, supply losses and the draft model. Even the 8B two-proposal case at 70% costs 2.00–2.13 W on these terms. There is no evidence of a subwatt 100–150 token/s dense implementation.

## Where to spend the next prototype cycle

1. **For interchangeable full models, test flash loading once.** Reuse the high-bandwidth storage in the player across titles. This saves cartridge masks, custom dies and wide removable joints but adds fast player memory and its energy cost. The [flash and node study](../reader-14b/README.md) prices the trade and gives bandwidth targets. The first benchmark should time batch-one decode on trained weights at 2k and 8k context, with the same draft policy on both.
2. **For the lowest-energy media, keep a shared base by the compute.** Sell small flash adapters when a common base is acceptable. For a different architecture, [the 512-wire limit](options.csv) at 150 tokens/s and 85% delivered service is 1.34B active W4 weights or 2.54B active W2. A sparse model designed for this budget must be evaluated separately for quality, expert traffic and arithmetic. It is a different workload from dense 8B or 14B.
3. **For a genuine streaming disc, build one 32-wire coupon first.** Compare matched permanent and removable channels. Measure total capacitance, select phase, reference noise, skew, energy on both rails and error-free payload at 1 Gb/s before trying 2 Gb/s. Add the actual pad ring, programmable delay and reference circuit. Follow the [measurement protocol](../reader-prototype/measurement/README.md) and [bench plan](../reader-prototype/bench.md). A 128-bit correctness test gives no useful BER guarantee.

## Reproduction

Run from this directory with Python 3.12 and [the pinned dependencies](../experiments/requirements.txt). The offline checks rebuild circuit digests, recompute timing margins, compare activity and power reports, rerun the schedule simulation and verify supply accounting. To regenerate raw results first follow the [analog](analog/README.md#reproduce), [forwarded clock](clock/README.md#reproduce), [digital](digital/README.md) and [coding](coding/README.md#reproduce) instructions. The public models and temporary tool databases remain outside the Git tree.

```sh
python3 -B architectures.py
python3 -B options.py
python3 -B target.py
python3 -B estimate.py
python3 -B plot.py
sh verify.sh
```

[Minimum wires](requirements.csv) · [Partial energy](partial_energy.csv) · [Alternative storage splits](options.csv) · [Timing and power accounting](estimate.py) · [Simulation](architectures.py) · [Tests](test_study.py)
