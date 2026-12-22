# Phase 0.5 · strict model readout study

The two architectures each have four conditions. The original seed-101 checkpoints supply the trainable bias runs with zero label smoothing. The other six fits use the same shuffled v1 examples, training budget and optimizer. All eight use width 64, eight layers, four heads and 128 input positions. The budget is 8,102 updates over 10,001,748 scored targets for each fit.

| Option | Meaning |
|---|---|
| `log1p_init` | Initialize each bias to the natural log of one plus its v1 training count. Learn it under a nonnegative projection. |
| `no_bias` | Freeze every bias at zero. The optimizer excludes all 4,096 frozen entries. |
| `0.00` | Use ordinary cross-entropy during training. |
| `0.03` | Mix the one-hot training target with 3% uniform mass over the vocabulary. |

The bias intervention changes both the initial values and the ability to learn them. It cannot isolate initialization alone. Every validation score uses ordinary cross-entropy. Training logs show the current batch's objective, which differs between smoothing conditions. Seed 101 provides an exploratory comparison.

[Protocol](../../../PHASE05.md) · [Trainer](../../../phase05_readout.py) · [Tests](../../../test_phase05_readout.py) · [Scoring](../../../phase05_score.py)

## Reproduce or verify

Run from `positive-nn-experiments` with local v1 inputs, the archived mixed schedule and both seed-101 Phase 0 checkpoints in place. The first command runs six tests on synthetic data. The loop verifies completed checkpoints, resumes partial runs from their last saved optimizer state and trains any missing new condition. The original Phase 0 checkpoints are read-only.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m unittest positive_lab.test_phase05_readout
for kind in nonneg_asym nonneg_cp
do
    for bias in log1p_init no_bias
    do
        for smoothing in 0.00 0.03
        do
            .venv/bin/python -Bu -m positive_lab.phase05_readout "$kind" "$bias" "$smoothing" --seed 101
        done
    done
done
```

The trainer checks source and corpus hashes, schedule identity, target count and final checkpoint contents. Each new checkpoint stores both total and trainable parameter counts. Each run records its objective, learning rate, gradient norm and bias range at regular intervals. The unit tests compare final weights bit for bit with the Phase 0 loop under the same two interventions on synthetic inputs and verify exact recovery after a simulated interruption.

## Verification for seed 101

The six new fits matched all logged Phase 0 step numbers, scored target counts and learning rates. Reconstructing initialization from the recorded seed gave identical weights outside the bias within each architecture. The four frozen biases stayed exactly zero at each logged step and after reload.

| Architecture | Bias | Smoothing | Trainable weights | Final bias minimum | Final bias maximum | Training record |
|---|---|---:|---:|---:|---:|---|
| nonneg_asym | log1p_init | 0% | 791,553 | 0.0000 | 11.1863 | [JSON](../../phase0/nonneg_asym_101.json) |
| nonneg_asym | log1p_init | 3% | 791,553 | 1.3423 | 11.2931 | [JSON](nonneg_asym_101_log1p_init_ls03.json) |
| nonneg_asym | no_bias | 0% | 787,457 | 0.0000 | 0.0000 | [JSON](nonneg_asym_101_no_bias_ls00.json) |
| nonneg_asym | no_bias | 3% | 787,457 | 0.0000 | 0.0000 | [JSON](nonneg_asym_101_no_bias_ls03.json) |
| nonneg_cp | log1p_init | 0% | 726,017 | 0.0000 | 11.4638 | [JSON](../../phase0/nonneg_cp_101.json) |
| nonneg_cp | log1p_init | 3% | 726,017 | 0.9737 | 11.5387 | [JSON](nonneg_cp_101_log1p_init_ls03.json) |
| nonneg_cp | no_bias | 0% | 721,921 | 0.0000 | 0.0000 | [JSON](nonneg_cp_101_no_bias_ls00.json) |
| nonneg_cp | no_bias | 3% | 721,921 | 0.0000 | 0.0000 | [JSON](nonneg_cp_101_no_bias_ls03.json) |

[Checkpoint and initialization hashes](verification.json) · [Validation results](../README.md)
