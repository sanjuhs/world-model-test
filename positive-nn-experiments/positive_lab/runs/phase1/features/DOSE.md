# Secondary check with equal perturbation lengths on each prefix

This check was added after seeing that matching training energy left differences on held-out words. It uses the same v2 validation prefixes and unchanged four-unit masks from the [primary probe](README.md). It covers layers 2 through 7.

At each prediction position the two edits are the selected and control residual vectors. Scale the longer edit down to the shorter length before downstream replay. If either is zero, keep both outcomes identical. No label, loss or model output chooses a scale. Each pair of applied edits is checked numerically.

Positive values mean the selected edit hurt prediction more than the equally sized control. CE is in nats. Mass is in percentage points. Overlap counts the fraction of target examples with two nonzero edits. Retained energy divides the common squared length by the original average squared length after macro-averaging. Low overlap or low retained energy limits the size of effects this check can detect. This check removes differences in edit size that may themselves be useful selectivity.

| Model | Seed | CE | Mass | Overlap | Retained energy |
|---|---:|---:|---:|---:|---:|
| semi_nonnegative | 101 | +0.00749 | +0.1132 | 17.7% | 9.1% |
| semi_nonnegative | 202 | +0.00703 | +0.1390 | 19.6% | 10.5% |
| semi_nonnegative | 303 | +0.01023 | +0.1441 | 21.2% | 7.3% |
| relu_signed | 101 | +0.00863 | +0.1332 | 32.8% | 16.0% |
| relu_signed | 202 | +0.01070 | +0.1227 | 31.4% | 15.9% |
| relu_signed | 303 | +0.00294 | +0.0299 | 34.0% | 14.6% |
| true_transformer | 101 | +0.00401 | +0.0403 | 100.0% | 24.7% |
| true_transformer | 202 | +0.00170 | +0.0317 | 100.0% | 26.8% |
| true_transformer | 303 | +0.00315 | +0.0583 | 100.0% | 12.5% |

[Per-category results](dose.json) · [Replay code](../../../phase1_features_dose.py)
