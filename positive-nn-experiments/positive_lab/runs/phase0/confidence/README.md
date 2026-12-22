# Is confidence part of the language gap?

Seed 101. Choose one temperature per frozen model on 128,931 validation targets. Score the other 127,903 validation targets after freezing this choice. The split groups related records and follows the [existing protocol](../../../CALIBRATION.md). Temperatures above one soften the probabilities. Every top prediction stayed identical. These are secondary scores on a subset and cannot change the full-validation gates.

| Model | Temperature | Overall PPL | Prose PPL | Exercise PPL | Overall top 1 | Mean confidence |
|---|---:|---:|---:|---:|---:|---:|
| bigram | 1.5 | 69.07 → 56.58 | 41.53 → 46.34 | 96.84 → 64.61 | 30.14% | 35.63% → 20.00% |
| nonneg_asym | 1.5 | 147.06 → 78.07 | 36.28 → 46.63 | 372.49 → 109.93 | 39.16% | 50.78% → 33.51% |
| nonneg_cp | 1.5 | 143.19 → 86.48 | 41.39 → 53.49 | 326.49 → 118.98 | 37.03% | 45.71% → 28.04% |
| true_transformer | 1.25 | 48.03 → 39.33 | 16.22 → 17.95 | 98.78 → 66.20 | 43.37% | 51.26% → 40.52% |
| semi_nonnegative | 1.25 | 44.75 → 36.07 | 15.25 → 16.88 | 91.48 → 59.72 | 44.85% | 53.56% → 43.14% |

Arrows compare raw and calibrated predictions. A remaining deficit after calibration means this single global temperature was insufficient to close it. The exercise score includes prompts. [Scores and hashes](results.json)
