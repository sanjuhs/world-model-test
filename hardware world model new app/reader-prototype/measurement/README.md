# Reduce paired rail captures

[Prototype overview](../README.md) · [Bench procedure](../bench.md)

**No bench measurements are included.** [capture.csv](capture.csv) is an empty template. The [tests](test_reduce_energy.py) use invented signals exclusively to check the arithmetic and rejection rules.

## Prepare one CSV per operating point

Run at least two independent repeats. Assign each repeat a unique `pair` ID and capture B (fixed) and C (removable) in each repeat. Include A (equivalent local delivery) for every repeat if you want full delivery overhead. Vary the order across repeats. Hold the payload, replay schedule, rail boundaries, environment and other test conditions fixed. Use equivalent clocks and background work in the quiet windows with payload transfer disabled.

Calibrate probe offsets, gains and channel delays independently. Export both endpoints on the same time base with adequate acquisition bandwidth. Record the calibration details and raw traces alongside the capture. The tool accepts **already calibrated** readings. It cannot verify calibration, detect lost samples between timestamps or reconstruct channel alignment.

Copy the template header exactly. Supply one row per synchronous sample with the following fields.

| Fields | Meaning |
| --- | --- |
| `pair`, `fixture`, `workload`, `calibration_id` | Repeat ID, A/B/C, replay identifier including pattern and schedule, and identifier for the combined calibration record. Use one workload and calibration record per file. |
| `window`, `t_ps` | `active`, `quiet_before` and `quiet_after`, each with elapsed integer picoseconds starting at zero. Include both boundaries. Match durations across all runs for each window type. A single `quiet` window is also accepted in place of both bracketing windows throughout the file. |
| `source_V`, `source_A`, `sink_V`, `sink_A` | Simultaneous voltages and signed currents in volts and amperes. Use positive supply voltages and positive current into each endpoint. Allocate shared rails once. Net energy on each supply must be nonnegative. |
| `expected_bits` | Positive integer target of unique useful bits. Repeat on every row, including quiet rows. |
| `attempted_bits`, `verified_bits`, `discarded_bits`, `error_events` | Cumulative integer counters from an independent scoreboard. Start each window at zero. Count completed attempts only. Attempted payload equals unique correct bits plus discarded payload, including failed or duplicate attempts. Exclude framing. Count errors separately. Quiet counters stay zero. |

Every active run must reach the target exactly. Keep startup, retries and failed work within the measured active interval. Never silently drop failed runs to meet this criterion. Report missed throughput or failed integrity separately. The tool rejects incomplete windows and mismatched verified workloads. Complete replays with recovered errors retain the error count and the energy cost.

## Run

From this directory with Python 3 and the standard library, check the synthetic cases and then process a populated copy of the template.

```sh
python3 -m unittest test_reduce_energy -v
python3 reduce_energy.py populated.csv > paired.json
```

[reduce_energy.py](reduce_energy.py) integrates the instantaneous product of voltage and current separately for each endpoint. Each adjacent sample pair contributes `(P₀ + P₁) × Δt / 2` in pJ for watts and picoseconds. For each run the JSON reports both rail energies, mean watts, counters, verified Gb/s and two energy metrics.

* **total_pJ_bit** divides both active rail energies together by unique verified bits.
* **dynamic_pJ_bit** first subtracts that fixture’s quiet mean watts multiplied by the active duration. For symmetric bracketing, the baseline is the average of the before and after mean powers. Time the quiet midpoints equally far from the active midpoint. This removes quiet draw, even when the two windows have different lengths. Keep total and quiet draw visible when judging a system power budget.

**C − B** estimates the change associated with the joint and its routing. With A present, **B − A** estimates fixed delivery overhead and **C − A** includes the whole removable path. Avoid adding C − B again. Negative differences remain visible.

Each comparison forms differences *within* a repeat before computing their mean, sample standard deviation and standard error of the mean (`SD / √n`). These describe repeatability under independent repeats. Calibration bias, time skew, probe loading, drift and common-mode errors require separate uncertainty analysis. Two repeats are a minimum for estimating scatter, insufficient for a design decision on their own.
