# Can one temperature close the gap to the bigram?

## Cross-entropy gap on the scoring half

Each value subtracts the bigram loss from the mean loss of the three seeds, in nats per token. A positive value favors the bigram. Both sides receive their own temperature before the second comparison.

| Model | Original gap | Calibrated gap | Outcome |
|---|---:|---:|---|
| signed | -0.26768 | -0.31877 | No initial deficit |
| A | +0.47281 | +0.34582 | Narrowed |
| B | +0.73421 | +0.51181 | Narrowed |
| C | +0.21642 | +0.25152 | Widened |
| tied_B | +0.38080 | +0.33711 | Narrowed |
| tied_signed | -0.01836 | -0.09528 | No initial deficit |

Every top-1 prediction stayed identical across 2,430,157 scoring decisions (127,903 tokens for each of 19 predictors). Scaling only redistributes probability. Perplexity is sensitive to the probabilities assigned to correct tokens even when they rank below first place.

## Split and scoring

| Half | Records | Assignment or story groups | Prose tokens | Exercise tokens | Total tokens |
|---|---:|---:|---:|---:|---:|
| fit | 2,112 | 2,002 | 51,531 | 77,400 | 128,931 |
| score | 2,113 | 2,005 | 51,042 | 76,861 | 127,903 |

Assignments, repeated contexts, stories and their overlapping windows stay on one side. Loss excludes repeated prefixes and padding. Exercises include the prompts. The scoring half plays no role in selecting a temperature. This is an exploratory split of the existing validation corpus.

- Fit record ID SHA-256 `6e30cf1dc22e726835bcff073b40aa1f5ea0d8042de2a76c2258ce1c83473715`
- Score record ID SHA-256 `a7e3d549511baa5d1de36ddd69e0006487b2c568b39cdac502b56aa0d09c817d`

## Perplexity and top-1 accuracy

Lower perplexity is better. Each arrow runs from the original to the calibrated value. T divides the final logits, so values above one flatten the distribution. A star marks the edge of the fixed grid. No extra search followed.

| Model | Seed | T | Overall PPL | Prose PPL | Exercise PPL | Top 1 | Prose top 1 | Exercise top 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bigram | — | 1.5 | 69.07 → 56.58 | 41.53 → 46.34 | 96.84 → 64.61 | 30.14% | 26.72% | 32.41% |
| signed | 101 | 1.25 | 53.16 → 41.37 | 18.01 → 21.17 | 109.10 → 64.53 | 44.69% | 42.81% | 45.94% |
| signed | 202 | 1.25 | 53.16 → 41.04 | 17.64 → 20.49 | 110.60 → 65.08 | 45.11% | 44.10% | 45.78% |
| signed | 303 | 1.25 | 52.24 → 41.01 | 17.51 → 20.63 | 107.96 → 64.73 | 45.03% | 43.42% | 46.10% |
| A | 101 | 1.5 | 110.73 → 82.83 | 50.25 → 71.04 | 187.12 → 91.73 | 35.38% | 31.58% | 37.90% |
| A | 202 | 1.5 | 106.00 → 81.95 | 46.00 → 65.59 | 184.52 → 95.01 | 35.36% | 32.32% | 37.37% |
| A | 303 | 1.5 | 115.98 → 75.32 | 47.50 → 59.03 | 209.81 → 88.55 | 37.09% | 32.69% | 40.01% |
| B | 101 | 1.5 | 128.78 → 92.87 | 55.30 → 74.25 | 225.76 → 107.75 | 34.73% | 30.64% | 37.45% |
| B | 202 | 1.5 | 146.20 → 91.52 | 55.68 → 69.31 | 277.56 → 110.07 | 35.18% | 30.51% | 38.27% |
| B | 303 | 1.5 | 158.39 → 98.97 | 55.19 → 68.55 | 319.02 → 126.31 | 34.26% | 31.02% | 36.42% |
| C | 101 | 1.25 | 90.74 → 75.36 | 44.58 → 50.89 | 145.48 → 97.80 | 36.44% | 32.58% | 38.99% |
| C | 202 | 1.25 | 84.11 → 71.73 | 42.91 → 49.47 | 131.51 → 91.81 | 36.35% | 33.27% | 38.39% |
| C | 303 | 1.25 | 82.65 → 71.28 | 44.30 → 51.20 | 125.05 → 88.79 | 36.33% | 33.06% | 38.50% |
| tied_B | 101 | 1.5 | 94.99 → 73.27 | 45.08 → 60.91 | 155.81 → 82.83 | 36.74% | 33.14% | 39.13% |
| tied_B | 202 | 1.5 | 101.41 → 78.34 | 43.49 → 60.70 | 177.95 → 92.81 | 36.42% | 33.40% | 38.42% |
| tied_B | 303 | 1.25 | 107.23 → 86.77 | 44.50 → 50.32 | 192.30 → 124.60 | 34.72% | 32.87% | 35.95% |
| tied_signed | 101 | 1.5 | 69.06 → 51.25 | 22.66 → 34.04 | 144.72 → 67.24 | 41.79% | 39.31% | 43.43% |
| tied_signed | 202 | 1.25 | 66.79 → 51.36 | 23.86 → 27.33 | 132.33 → 78.08 | 42.13% | 39.67% | 43.77% |
| tied_signed | 303 | 1.25 | 67.62 → 51.72 | 24.97 → 28.31 | 131.05 → 77.19 | 41.50% | 38.13% | 43.75% |

## Confidence on the scoring half

Mean confidence is the probability of the most likely token. Expected calibration error (ECE) is the token-weighted absolute difference between confidence and accuracy within ten equal-width bins. A lower ECE need not imply a lower perplexity. The grid minimizes loss on the fitting half.

| Model | Seed | Top 1 | Mean confidence | ECE |
|---|---:|---:|---:|---:|
| bigram | — | 30.14% | 35.63% → 20.00% | 5.57% → 10.14% |
| signed | 101 | 44.69% | 55.31% → 44.79% | 10.62% → 5.87% |
| signed | 202 | 45.11% | 56.15% → 45.65% | 11.04% → 6.04% |
| signed | 303 | 45.03% | 55.32% → 44.77% | 10.29% → 6.20% |
| A | 101 | 35.38% | 42.37% → 24.62% | 6.99% → 10.80% |
| A | 202 | 35.36% | 42.71% → 24.36% | 7.36% → 11.00% |
| A | 303 | 37.09% | 47.70% → 28.51% | 10.61% → 8.71% |
| B | 101 | 34.73% | 41.26% → 22.90% | 6.53% → 11.84% |
| B | 202 | 35.18% | 46.09% → 26.69% | 10.91% → 8.49% |
| B | 303 | 34.26% | 43.44% → 25.12% | 9.17% → 9.15% |
| C | 101 | 36.44% | 42.34% → 31.78% | 5.90% → 6.22% |
| C | 202 | 36.35% | 40.04% → 29.64% | 3.88% → 7.30% |
| C | 303 | 36.33% | 40.65% → 30.24% | 4.51% → 6.79% |
| tied_B | 101 | 36.74% | 44.70% → 24.43% | 7.96% → 12.30% |
| tied_B | 202 | 36.42% | 43.86% → 23.77% | 7.44% → 12.64% |
| tied_B | 303 | 34.72% | 40.76% → 29.82% | 6.08% → 6.21% |
| tied_signed | 101 | 41.79% | 54.21% → 34.29% | 12.42% → 9.68% |
| tied_signed | 202 | 42.13% | 53.37% → 42.57% | 11.30% → 5.54% |
| tied_signed | 303 | 41.50% | 53.64% → 43.02% | 12.14% → 6.06% |

A residual gap may reflect errors in which tokens are preferred or confidence changes across contexts. One global scalar cannot separate these causes. This diagnostic measures next-token probabilities. It cannot demonstrate improved reasoning or answer accuracy.

[Frozen protocol](../../CALIBRATION.md) · [Scores, bins and hashes](scores.json) · [Evaluator](../../calibration.py)
