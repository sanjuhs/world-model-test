# Do older words help a small language model?

[window_v2.py](../../../window_v2.py) compares short continuations of the same
eight-layer model at 128 and 256 input positions. The paired evaluation also
asks whether the identity of the extra words matters. This is an exploratory
single-seed check on new stories. It does not touch the reserved split.

## Running locally

From the repository root, verify the synthetic windows first.

```sh
.venv/bin/python -B -m positive_lab.window_v2 --smoke
```

The smoke check uses small randomly initialized networks and synthetic IDs.
It checks that extending the relative positions preserves short-input states,
that both streams have the same targets per update, and that the exact probes
preserve all 128 recent IDs. It also checks one synthetic optimizer step per arm.
It does not load training checkpoints, read a corpus, or save results.

For the experiment, run the following after packing v2 and completing the
three mixed-order v1 checkpoints.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m positive_lab.window_v2 --run --threads 1
```

Use `--arms C signed` or `--arms tied_B` to restrict the run. The default
includes all three. Use one or two CPU threads consistently across runs.
The script checks source, data and checkpoint hashes and reuses finished
conditions. Interrupted conditions restart from the original checkpoint.
The directory contains only inputs, results and the local lock. The adapted
models are disposable. Existing checkpoints stay unchanged.

## Paired design

- The starts are seed 101, stage four, from `mixed64` for C and signed and
  `mixed_tied64` for tied B. All eight layers are active.
- Both training branches receive the same expansion. Keep learned distances
  0–127 exactly. For every head of every layer, initialize distances 128–255
  to that head's learned distance-127 value. The new columns are trainable.
  Rebuild the causal mask and relative-distance indices at width 256, checking
  their original 128-by-128 blocks. Each branch has 790,529 parameters.
- Use only the four packed train and validation waves of the `stories`
  source. Sort documents by SHA-256 of `684329/<id>` and take whole stories
  through 250,000 train and 20,000 validation targets. Require disjoint IDs
  and families. The current pack gives 250,195 targets in 1,471 training
  stories and 20,123 in 120 validation stories. These include EOS.
- Predict the first 128 targets, then score consecutive chunks of up to
  64 targets. The left context can extend to 128 or 256 inputs measured
  from the chunk end. Both streams train once on every target in the same
  order, grouped into the same 200 updates of up to 16 windows. Padding
  and overlapping history never count as targets or calibration samples.
- Use a fresh AdamW state for each continuation, learning rate 0.001, betas
  0.9 and 0.95, weight decay 0.01, gradient clipping at one. Only the final
  layer predicts. Keep the v1 model constraints and update C's thresholds
  after each batch. There is no early stopping or checkpoint selection.
- Training updates and labels match. Compute differs. The short branch
  processes 407,264 padded input positions and the long branch processes
  522,096, with additional quadratic attention cost.

## How to read the results

Each arm has a `before`, `128` and `256` JSON file. The two numbered files
identify training width. Each file evaluates **both** widths on exactly the
same validation targets.

**Rolling losses** cover all targets and separately the first 128 and the
4,867 later targets. The early scores must agree within 0.00002 nats for
each frozen state. Later tokens have different amounts of history within
each chunk. The following probes isolate a precise cutoff.

**Exact late probes** score one non-EOS word every eight positions, starting
at a fixed random offset after 144 preceding text tokens. The 403 targets
come from 77 stories. Every probe measures the same next-token loss with
three inputs in this column order.

1. Exactly the last 128 preceding tokens.
2. The real history up to 256 inputs, including BOS when it fits.
3. The same length as the second condition, replacing only the portion
   before the final 128 inputs with the start of a different validation
   story. Keep BOS whenever it appeared in the original history.

Only 34 targets have the full 256 inputs. All donor histories differ.
A donor introduces an unnatural seam. The real-versus-donor contrast can
reflect interference from unrelated words. A positive gain over **both**
the shorter prefix and donor is stronger evidence of useful older context.

Each `*_summary.json` reports paired gains in nats per token. Positive
values favor the second condition in the comparison.

| Field | First loss minus second loss |
|---|---|
| deployed | Train and score at 128 minus train and score at 256 |
| training_at_fixed_128 | Train at 128 minus train at 256, both scored at 128 |
| training_at_fixed_256 | Train at 128 minus train at 256, both scored at 256 |
| within_long | After long training, last 128 minus real longer history |
| versus_donor | After long training, donor history minus real longer history |

Interpret the deployed comparison alongside the two within-model checks.
All intervals are descriptive 2.5th–97.5th percentiles from 2,000 paired
whole-story bootstrap samples. They capture variation across sampled stories
only. They cannot resolve training-seed variation or isolate a specific
reasoning mechanism. Losing the opening BOS when shortening the input is
another possible explanation for a gain over the short condition alone.
