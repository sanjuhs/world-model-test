# Phase 0 · scale decision

This is a one-seed screen for the proposed architecture changes. Keep the
existing studies independent. This experiment stops after scoring the four
width-64 models. It contains no launch path to a larger study. A promising
result needs paired replications before a decision to invest more compute.

## Fixed checks

One **fully nonnegative** architecture must pass every row. A signed or
semi-nonnegative control cannot qualify it. A missing or partial run stays
pending. Only final checkpoints count.

| Check | Pass condition |
|---|---|
| Language | Lower perplexity than the train-fitted previous-token predictor on the same validation tokens, also below 55 overall and 30 in prose |
| Deep attention | Every effective VO rank in layers 2–8 exceeds 5 and replacing all seven attention updates by their training means increases CE by more than 0.15 nats per token |
| State and context | Layer 8 uncentered effective rank exceeds 10, eight-token matched gain is at least 0.020 nats overall and positive in prose |
| Variable binding | More than 80% of the 450 three-owner mixed-length validation scenes solved on the short unseen question, all six answers correct |

For “5–10 times 0.004” this screen uses the lower bound 0.020. For the VO
criterion it uses the weakest of the seven layers. The baseline and numerical
language targets are separate requirements. This is a decision rule for this
pilot. It does not establish the maximum performance of an architecture family.

## Models and data

All arms have eight fixed layers at width 64, four 16-dimensional heads and
context 128. Each sees the same 8,102 shuffled batches of 10,001,748 scored
v1 targets in the existing mixed64 order. Training starts from scratch with
seed 101. AdamW uses a peak learning rate of 0.003, 200-step warmup, one cosine
decay to 10%, gradient clipping at 1 and weight decay 0.01. The only loss is
at the final layer. All output biases start at log(1 + training token count).
The trainable bias remains nonnegative for the strict arms. No model selection,
calibration or training uses test data.

* The Transformer uses pre-RMSNorm, RoPE, causal attention including self,
  additive residuals and a 4d GELU feedforward layer.
* The semi-nonnegative control uses the same signed backbone with ReLU hidden
  activity and projected nonnegative feedforward output weights.
* Both strict models project weights to the nonnegative orthant and normalize
  incoming columns. Attention uses bounded cosine similarity with exponential
  distance decay. Half the heads include self and half read the strict past,
  with a first-token fallback. The distance rule is computed for the configured
  context, with no table of learned offsets. Per-channel attention and MLP
  gates start at 0.1 and can be learned down to zero. Both have tied 4d
  feedforward factors, unit-L2 inputs and fourth-power competition in groups
  of eight. A smooth divisive update suppresses small residual coordinates.
  Scores, states and logits use nonnegative arithmetic. Training gradients,
  optimizer state and diagnostics are outside this guarantee.
* The asymmetric model has independent Q, K, V, O. The tied model shares
  Q with K and uses a single VO factor and its transpose. This changes
  parameter count and ties two operations together. The screen cannot assign
  a difference to QK or VO separately. The optional scale-coupled ReLU
  threshold is a signed-intermediate ablation excluded from strict runs.

## Measurement

Language results pool 256,834 scored validation targets from the four lessons.
Padding and repeated overlap are excluded. Each layer's fixed intervention
vector is the mean attention update over scored tokens from eight training
batches per lesson. Replacing layers 3–8 is a secondary check for the role
of layer 2. VO effective rank uses the full product V O or B Bᵀ. State rank
uses the final hidden vectors before readout. Both use the exponential of the
entropy of normalized squared singular values, without centering.

The existing eight-token probe permutes labels within groups having equal
source, lesson, mode, position and eight-token suffix. Its gain is permuted
minus actual loss. Identical earlier prefixes can dilute the contrast, especially
in prose. A suffix-only predictor is a negative control. The supplementary
passage and layer probes help interpret the results and cannot change a gate.

Binding follows the mixed-length varied-run task with a freshly trained copy
of each architecture and its own 61-word vocabulary. It tests the architecture's
ability to learn retrieval under supervision. It does not measure zero-shot
retrieval by the language checkpoint. Each copy sees 99,900 training questions
in 1,561 updates, with common optimizer settings in [phase0_binding.py](phase0_binding.py).
The three-owner brief questions require each owner to be correct in forward
and reversed clause order. The pilot uses validation with a different model
size, learning-rate schedule and seed from the archived five-seed test study.

## Reproduction

Run from positive-nn-experiments. The trainer resumes from its latest
1,000-step snapshot. Completed training and binding records are checked against
source and checkpoint hashes before reuse. The legacy audit needs the saved
original checkpoints and the prior context study.

```sh
for kind in nonneg_asym nonneg_cp true_transformer semi_nonnegative
do
    .venv/bin/python -B -m positive_lab.phase0_train "$kind" --seed 101
done
.venv/bin/python -B -m positive_lab.phase0_binding --seed 101
.venv/bin/python -B -m positive_lab.phase0_legacy
.venv/bin/python -B -m positive_lab.phase0_report --seed 101
```

The per-layer measurements on the first five validation batches per lesson
are descriptive. They include one-layer-at-a-time attention replacement,
with a separate mean for each layer. The individual effects need not sum
to the joint effect. Run the following additional commands for the final
layer profiles, binding interventions, QA controls, and comparison view.

```sh
.venv/bin/python -B -m positive_lab.phase0_layers
.venv/bin/python -B -m positive_lab.phase0_effects
.venv/bin/python -B -m positive_lab.phase0_binding_errors
.venv/bin/python -B -m positive_lab.phase0_evidence
.venv/bin/python -B -m positive_lab.phase0_view
```

For optional training curves, start the layer command with `--monitor`
alongside the trainers. It samples atomic optimizer snapshots at 1,000-step
intervals. The final results are independent of this monitor.
