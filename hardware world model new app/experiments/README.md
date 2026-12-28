[Player gallery](../README.md) · [Decode model and CSV guide](method.md) · [Eight-lane circuit](slice.md) · [Bench plan](../notes/reader-proposal.md)

# Can the player stream an 8B model under one watt?

**The storage-only disc clears 10 tokens/s in the reference simulation, with little throughput margin.** It sustains 10.51 tokens/s and needs 0.829 W when paced to 10. Moving dense arithmetic onto the cartridge raises the simulated ceiling to 18.72 tokens/s and reduces power at 10 to 0.489 W. Both estimates depend on assumed silicon performance and energy. No hardware, model checkpoint or device-specific channel was measured.

The first prototype worth testing is an eight-lane reader at **1 Gbit/s per wire**. Compare it with a fixed route and a local reference before committing to a custom ROM. At that rate, power can become the limiting factor well before the electrical timing screen fails.

![Simulated 8B throughput versus raw lane speed, and storage-only power versus incremental endpoint energy](figures/system.png)

## What changes the answer?

- **Weight traffic.** Each 8B token consumes 4 GB of four-bit weights. One 16-bit scale per 64 weights increases that to 4.25 GB, or 42.5 GB/s at 10 tokens/s. The connector can carry 51.2 GB/s after framing. At saturation the schedule delivers **44.68 GB/s**. Near-ROM compute sends about 1.70 MB of vectors per token instead, at the expense of putting engines and local scratch space on each disc.
- **Time.** The 8B storage case takes 95.12 ms per token. Link service accounts for 83.01 ms, injected pauses average 3.06 ms and attention takes 8.39 ms. Fill, drain and barriers account for the remaining 0.66 ms. The 44.64 ms of dense arithmetic and 6.39 ms of bank reads largely overlap transmission.
- **Headroom.** The [rate search](data/cutoffs.csv) gives a minimum of about 944.44 Mbit/s raw per lane for 10 tokens/s. A 40 GB/s receiver drops throughput to 8.45 tokens/s. Removing double buffering drops it to 7.17. Doubling the cache length from 2,048 to 4,096 drops it to 9.66. Increasing the bank clock from 62.5 to 100 MHz only gets to 10.52. [All variations](data/sensitivity.csv)
- **The 20 tokens/s target.** Neither 8B reference reaches it. At 2 Gbit/s the storage scheduler plateaus at 17.65 tokens/s, and the nominal contact path already fails its timing guard. Near-ROM reaches 20.32 when KV bandwidth doubles to 64 GB/s. The latter assumes unchanged unit energy, giving 0.878 W at 20.

## Model sizes and rate targets

The table uses **watts / millijoules per delivered token** at each requested rate. The common assumptions are 512 lanes at 1 Gbit/s each, 80% framing efficiency, 2,048 cached tokens, 100 mW fixed power and **1 pJ per payload bit** for all incremental dynamic link costs. The [operating points](data/targets.csv) include J/token, GB/s, component costs and saturation. The [method](method.md) explains the synthetic workloads.

| Model | Where dense work runs | Max tokens/s | 5 tokens/s | 10 tokens/s | 20 tokens/s |
|---|---|---:|---:|---:|---:|
| 1B | Player | 75.68 | 0.152 / 30.32 | 0.203 / 20.32 | 0.306 / 15.32 |
| 1B | Near ROM | 127.21 | 0.130 / 26.07 | 0.161 / 16.07 | 0.221 / 11.07 |
| 3B | Player | 27.80 | 0.238 / 47.53 | 0.375 / 37.53 | 0.651 / 32.53 |
| 3B | Near ROM | 49.59 | 0.174 / 34.78 | 0.248 / 24.78 | 0.396 / 19.78 |
| 8B | Player | 10.51 | 0.464 / 92.87 | 0.829 / 82.87 | Rate missed |
| 8B | Near ROM | 18.72 | 0.294 / 58.88 | 0.489 / 48.88 | Rate missed |

At saturation, 8B storage costs 0.866 W and 0.08238 J/token. Near-ROM costs 0.828 W and 0.04422 J/token. For missed targets the CSV reports achieved throughput and power at that throughput. A low power reading at a missed rate does not count as success.

## How expensive can the reader be?

Keep three calculations separate.

1. **Original thought experiment.** A hypothetical 0.5 W integrated reference at 10 tokens/s leaves another 0.5 W. At 320 Gbit/s without scales the boundary is 1.5625 pJ/bit. The [arithmetic check](data/anchor.csv) reproduces 0.66, 0.82, 1.14 and 2.10 W for net transfer costs of 0.5, 1, 2 and 5 pJ/bit.
2. **Component model.** At 10 tokens/s, the 8B model uses 0.489 W before incremental dynamic delivery. This includes link bias. With scales included, **1.504 pJ per payload bit** is approximately the 1 W boundary at 340 Gbit/s. Stay below that cost. At 2 pJ/bit, the player would draw 1.169 W at 10 tokens/s. A 1 W cap would limit it to 8.42 tokens/s. [Energy sweep](data/link_energy.csv)
3. **Circuit plus endpoint model.** Replace the aggregate link coefficient with signal work from the [eight-lane simulation](slice.md) plus an assumed active endpoint cost for serializers, clocking, receiver logic and buffering. The table below uses 0.5 pJ/bit for those electronics. The contact increment is already part of the full path increment.

| 8B at 10 tokens/s, 1 Gbit/s per wire | Contact alone C − B | Signal path C − A | Endpoint limit for 1 W | Total with 0.5 pJ/bit endpoints |
|---|---:|---:|---:|---:|
| Nominal +1 pF, random | 0.237 pJ/bit | 0.713 pJ/bit | 0.791 pJ/bit | 0.901 W |
| Nominal +1 pF, correlated four-bit | 0.178 pJ/bit | 0.537 pJ/bit | 0.966 pJ/bit | 0.841 W |
| Heavy +3.5 pF, random | 0.771 pJ/bit | 1.246 pJ/bit | 0.258 pJ/bit | 1.082 W |

[Combined cases](data/combined.csv) use the same endpoint cost at both traffic patterns. The fixed-route overhead dominates the nominal random case. The joint dominates with heavier loading. A broad [component cost grid](data/cost_grid.csv) spans 0.391–1.704 W for 8B storage and 0.221–1.345 W for near-ROM at 10 tokens/s. These are extremes of chosen inputs. They carry no likelihood or confidence level.

## What to measure first

**Hypothesis.** At 0.8 V, 45 Ω drive, 1 Gbit/s and 0.5 pJ/bit for the active endpoints, random traffic reaches the power boundary at about **2.33 pF of added shunt load per wire**. The modeled timing guard reaches zero around 4.50 pF. Correlated traffic shifts the power boundary to 3.90 pF. These [crossings](data/joint_limits.csv) hold the other RLC values fixed. Use them to choose loads for the fixture sweep. A connector specification requires physical measurements.

Build the matched A/B/C fixtures in the [bench protocol](../notes/reader-proposal.md). Replay the [archived bytes](data/slice_payloads.csv). Check 5 Gbit/s per slice for the original weight-only budget, then **5.3125 Gbit/s** with scales. In the component model the latter allows 7.99 mW of incremental dynamic delivery per slice after fixed power. Nominal random signaling uses 3.79 mW, leaving about 4.20 mW for active electronics. Measure idle and active draw at both ends and compare the difference at equal verified throughput. Check the full power boundary again if measured idle differs from the assumption.

Use actual IBIS and connector S-parameters. Repeat with wear, pressure, skew and multiple groups switching. A clean synthetic replay establishes no BER. An initial per-lane 95% screen for BER below 10⁻¹² needs about 3 × 10¹² error-free raw bits at fixed conditions, about 50 minutes at continuous 1 Gbit/s. The [test plan](../notes/reader-proposal.md) gives the statistical assumptions.

## Reproduce locally

From this directory, use Python 3.12 with the [pinned dependencies](requirements.txt). No cloud, accelerators, checkpoints or network services are needed after installation. The commands replace generated CSVs and plots in this folder.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python decode.py
.venv/bin/python slice.py
.venv/bin/python boundaries.py
.venv/bin/python plot.py
.venv/bin/python -m unittest discover -v
```

[Decode implementation](decode.py) · [Circuit solver](slice.py) · [Combined boundaries](boundaries.py) · [System plot](plot.py) · [All CSVs](data/) · [Timing tests](test_pipeline.py) · [Accounting tests](test_decode.py) · [Circuit tests](test_slice.py)
