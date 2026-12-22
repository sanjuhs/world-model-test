# Does sharing query and key weights help a strictly nonnegative language model?

At seed 101, tying Q to K changed v1 prose perplexity by +6.43 and left layer-eight effective rank at 4.84/64. This single paired run is an exploratory comparison.

Both models saw the same 10,001,748 v1 targets in 8,102 updates. They share width 64, eight layers, four heads, 128-token windows, a trainable log-count bias and 3% training label smoothing. The two initializations are identical outside K. Sharing Q and K removes 32,768 parameters. Each layer retains independent V and O matrices with the original 0.04 initialization density and direct output orientation. All losses below use ordinary cross-entropy. Both validation sets were kept out of training.

## Language

Lower perplexity is better. Each row pools the indicated targets across all four validation stages.

| Validation subset | Targets | Asymmetric | Q=K | Change in nats per target |
|---|---:|---:|---:|---:|
| v1 all | 256,834 | 70.26 | 75.21 | +0.0681 |
| v1 prose | 102,573 | 32.35 | 38.78 | +0.1812 |
| v1 exercises | 154,261 | 117.68 | 116.85 | -0.0071 |
| v1 rare exercise tokens | 9,853 | 43903.09 | 39880.60 | -0.0961 |
| v2 all | 218,669 | 110.63 | 127.68 | +0.1433 |
| v2 prose | 137,073 | 43.54 | 51.29 | +0.1638 |
| v2 exercises | 81,596 | 529.97 | 590.96 | +0.1089 |

Rare tokens occur fewer than 500 times in v1 training. The v2 scores measure transfer to unseen material. Compare models within each row because the two corpora differ.

## Context and attention

| Model | L8 rank | L8 top energy | Median VO rank L2–8 | ΔCE L2–8 | ΔCE L3–8 | 8-token gain | Prose gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| nonneg_asym | 5.92 | 66.8% | 6.84 | +0.7167 | +0.3678 | +0.03260 | +0.00249 |
| nonneg_qk | 4.84 | 71.0% | 3.38 | +0.8171 | +0.4750 | +0.03129 | +0.00184 |

Positive ΔCE means replacing attention updates with fixed training means worsened validation loss. Positive gain means earlier context helped when the last eight tokens matched. Of 2,236 matched prose positions, only 125 had different prefixes.

## Passage use and answer changes

| Model | v1 exact with passage | v1 shuffled | Log probability gain | Both exact | Both preferred |
|---|---:|---:|---:|---:|---:|
| nonneg_asym | 4.23% | 3.64% | +0.1634 | 0/139 | 2/139 |
| nonneg_qk | 3.54% | 3.68% | +0.0648 | 0/139 | 1/139 |

The first two columns compare the same 2,909 questions with intact and length-matched shuffled passages. The final columns require both assignments of each changed-answer pair.

| Model | v2 choices | v2 free answers | Whole families by choice | Whole families by generation | Both generated per pair |
|---|---:|---:|---:|---:|---:|
| nonneg_asym | 306/636 | 13/636 | 0/306 | 0/306 | 0/366 |
| nonneg_qk | 304/636 | 8/636 | 1/306 | 0/306 | 0/366 |

A family passes only when every changed passage receives its own correct answer. The 366 unordered pairs include six pairs per four-way family and share passages. These are language-model scores. The supervised owner-retrieval task uses separate weights.

## Phase 0.5 language checks

| Model | Language | Deep attention | State and context | Passage effect |
|---|---|---|---|---|
| nonneg_asym | Fail | Pass | Fail | Pass |
| nonneg_qk | Fail | Fail | Fail | Fail |

The layer-eight rank remains below 10.
New residual designs are deferred under the [Phase 1 protocol](../../../PHASE1.md). One seed cannot establish a general effect of tying or a limit on positive residual streams.

[Full results](results.json) · [Training record](nonneg_qk_101.json) · [Checks and thresholds](../../../PHASE05.md) · [Training code](../../../phase1_strict.py) · [Scoring code](../../../phase1_strict_score.py)

Reproduce from `positive-nn-experiments` with the archived Phase 0.5 reference in place.

    .venv/bin/python -B -m unittest positive_lab.test_phase1_strict
    .venv/bin/python -Bu -m positive_lab.phase1_strict
    .venv/bin/python -Bu -m positive_lab.phase1_strict_score
