# Reproduce the Phase 0.5 screen

For a concise interpretation, start with the [review brief](GEMINI_REVIEW.md). The local project, original Phase 0 seed-101 runs, mixed64 schedule and corpus directories are required. The review zip contains code and measurements for inspection. It omits weights, text corpora and machine-specific process records. Start in `positive-nn-experiments` with the original virtual environment. The commands below stop at width 64. Running the trainers when all checkpoints exist verifies their stored records.

## Matched language training

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 101 202 303; do
  for model in semi_nonnegative true_transformer; do
    .venv/bin/python -Bu -m positive_lab.phase0_train "$model" --seed "$seed"
  done
done
for model in nonneg_asym nonneg_cp; do
  for bias in log1p_init no_bias; do
    for smoothing in 0.00 0.03; do
      .venv/bin/python -Bu -m positive_lab.phase05_readout "$model" "$bias" "$smoothing"
    done
  done
done
```

Each model saw the same shuffled 10,001,748 targets exactly once. Seed 101 reuses all four original models. For those models the original validation health records are checked against the evaluation inputs and checkpoint hashes. The second and third seeds replicate the language pair. The new strict conditions change only the specified readout and training loss settings. The output files for the two additional language pairs use the Phase 0 trainer's original directory. The original decision and seed-101 weights remain unchanged.

## Diagnostics, retrieval and reports

```sh
.venv/bin/python -Bu -m positive_lab.phase05_score
.venv/bin/python -Bu -m positive_lab.phase05_answers
.venv/bin/python -Bu -m positive_lab.phase05_features
.venv/bin/python -Bu -m positive_lab.phase05_binding qk_only nonneg_asym hybrid_03 true_transformer
.venv/bin/python -Bu -m positive_lab.phase05_binding nonneg_cp vo_only hybrid_12 semi_nonnegative
.venv/bin/python -Bu -m positive_lab.phase05_binding_report --recompute
.venv/bin/python -Bu -m positive_lab.phase05_report
.venv/bin/python -B -m unittest discover -s positive_lab -t .
.venv/bin/python -B -m unittest discover -s curriculum -t .
```

All Phase 0.5 scores use validation only. Each program checks for existing results. The scores are keyed by the final checkpoint. The feature audit selects on training prefixes and evaluates on different nouns in validation. The pair and factorial decisions come from [the protocol](../../PHASE05.md). The additional [answer loss check](../../phase05_answers.py) validates each token boundary and recombines the prompt and answer losses to cross-check the original loss totals.

Separate runs can execute concurrently. For this run, two score workers used `--worker 0 --workers 2 --follow` and `--worker 1 --workers 2 --follow`. Feature and answer scoring used `--follow` as checkpoints arrived. There are six Track A language models and eight Track B language models. Track C measures eight separately trained networks, with both a halfway and a final checkpoint. Its score has no effect on Track A eligibility.

## Reading the measurements

* [Results](results.json) holds compact comparisons and decisions. [Scores](scores/) holds 14 full model records with validation inputs, loss breakdowns, passage interventions and v2 question families. The nested `health.gates` fields are preserved diagnostics under the old Phase 0 rule. Use the top-level `gates` for the revised Phase 0.5 rule.
* [Answers](answers/) holds the frozen-checkpoint exercise decomposition. Answer text includes punctuation and excludes the end marker. Exercise scores in the main tables include the prompt and the end marker.
* [Feature results](features/results.json) include per-layer rates, the selected units and their controls. [Retrieval results](binding/results.json) include initialization hashes, middle-owner errors and intervention counts.
* [Original Phase 0](../phase0/README.md) and [readout conditions](readout/README.md) supply the baseline context and verification details.
