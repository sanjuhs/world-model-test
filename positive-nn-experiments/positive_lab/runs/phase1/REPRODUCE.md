# Reproducing Phase 1

Start in `positive-nn-experiments`. Use the original Python environment, both local corpora, the mixed64 schedule and the archived Phase 0 and 0.5 checkpoints. The review zip is for reading code and measured results. It omits weights, raw corpora and local process records. The standalone HTML works offline.

## Main language comparison

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 101 202 303; do
    for kind in semi_nonnegative relu_signed true_transformer; do
        .venv/bin/python -Bu -m positive_lab.phase1_train "$kind" --seed "$seed"
    done
done
.venv/bin/python -Bu -m positive_lab.phase1_score
.venv/bin/python -Bu -m positive_lab.phase1_reference
.venv/bin/python -Bu -m positive_lab.phase1_compare
.venv/bin/python -Bu -m positive_lab.phase1_qa_errors
.venv/bin/python -Bu -m positive_lab.phase1_mentions
.venv/bin/python -Bu -m positive_lab.phase1_features
for seed in 101 202 303; do
    .venv/bin/python -Bu -m positive_lab.phase1_features_dose --seed "$seed"
done
.venv/bin/python -Bu -m positive_lab.phase1_features_dose
```

Each fit pins a byte-level hash of all 7,002 input and target batches. The trainer validates the checkpoint, training history, initial tensors and dependencies on reload. Wave one is already shuffled. Length bucketing, padding, target masks and the fixed shuffle match the project’s v2 loader. The seed changes the model, never the data order. Each training row carries its actual number of scored targets. The per-step losses in the logs come from individual batches with different difficulty. Compare pooled validation results.

For concurrency, the runs used one CPU thread per training process. Both scoring programs can follow arriving checkpoints with three workers using `--workers 3 --worker i --follow` for indices 0, 1 and 2. The programs verify existing complete scores before reuse. The bootstrap uses 10,000 paired document draws at fixed seed 721055. Scores for controls are compared to v1-trained references with their own training frequencies and a different update count. This is a comparison of complete training recipes.

## Independent tests

```sh
.venv/bin/python -Bu -m positive_lab.phase1_strict
.venv/bin/python -Bu -m positive_lab.phase1_strict_score
.venv/bin/python -Bu -m positive_lab.phase1_binding qk_init
.venv/bin/python -Bu -m positive_lab.phase1_binding semi_prompt
.venv/bin/python -Bu -m positive_lab.phase1_binding_report --recompute
.venv/bin/python -B -m unittest discover -s positive_lab -t .
.venv/bin/python -B -m unittest discover -s curriculum -t .
```

The strict model aliases K to Q in an isolated copy of the baseline architecture, preserving the old checkpoint loaders and reference hashes. Checkpoints and reports from earlier phases are kept intact. The initialization-only binding arm uses a copy, leaving two trainable tensors. Replaying the three archived binding controls checks that comparisons use the same validation examples.

## Report

Run `.venv/bin/python -Bu -m positive_lab.phase1_report` after the completed cohorts and any triggered control. Review [the decision rules](../../PHASE1.md), [word selection and matching](features/METHODS.md), [binding design](binding/PROTOCOL.md), [strict comparison](strict/README.md) and [unfiltered completions](SAMPLES.md). The [review brief](GEMINI_REVIEW.md) is a separate interpretation of these measurements.
