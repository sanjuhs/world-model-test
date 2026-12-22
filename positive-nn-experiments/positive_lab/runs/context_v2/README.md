# Does the earlier prefix help when the last tokens match?

All scores use frozen eight-layer models on the same four validation lessons. The earlier-prefix gain is shuffled minus actual next-token loss in nats per matched token. Positive values mean the original pairing predicts the next token better.

## Coverage

| Suffix | Scope | Matched / total | Coverage | Identical prefix | Same label |
|---:|---|---:|---:|---:|---:|
| 4 | All | 91,074 / 256,834 | 35.46% | 18.94% | 76.95% |
| 4 | Prose | 8,014 / 102,573 | 7.81% | 65.06% | 52.75% |
| 4 | QA | 78,752 / 143,194 | 55.00% | 14.69% | 79.00% |
| 4 | Writing | 4,308 / 11,067 | 38.93% | 10.96% | 84.52% |
| 8 | All | 45,429 / 256,834 | 17.69% | 15.22% | 81.15% |
| 8 | Prose | 2,236 / 102,573 | 2.18% | 94.41% | 42.80% |
| 8 | QA | 40,739 / 143,194 | 28.45% | 11.52% | 82.88% |
| 8 | Writing | 2,454 / 11,067 | 22.17% | 4.40% | 87.37% |

Within source, lesson, response mode, window position and exact ordered suffix, we cycle next-token labels after shuffling each group with seed 84137. Singleton groups are excluded. All matches contribute to gain, including identical prefixes and labels. A predictor using only the matched suffix has zero gain at both lengths.

## Mean gain across available seeds

| Schedule | Model | Runs | All 4 | All 8 | Prose 4 | Prose 8 | QA 4 | QA 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tied64 | tied_B | 3 | +0.050042 | +0.020841 | +0.026924 | -0.000421 | +0.053036 | +0.020669 |
| tied64 | tied_signed | 3 | +0.208168 | +0.123186 | +0.220619 | +0.006093 | +0.207035 | +0.122412 |
| mixed64 | C | 3 | +0.033523 | +0.003326 | +0.023875 | +0.000556 | +0.035722 | +0.003490 |
| mixed64 | signed | 3 | +0.285606 | +0.178880 | +0.376950 | +0.013467 | +0.277582 | +0.179629 |
| growing64 | signed | 3 | +0.285597 | +0.183478 | +0.339045 | +0.012834 | +0.280844 | +0.183712 |
| growing64 | B | 3 | +0.046060 | +0.008092 | +0.019210 | +0.000558 | +0.050399 | +0.007971 |
| growing64 | C | 3 | +0.040995 | +0.003941 | +0.017689 | +0.000782 | +0.045000 | +0.004010 |
| growing64 | A | 3 | +0.046646 | +0.006101 | +0.029268 | +0.000783 | +0.049782 | +0.004931 |
| mixed_tied64 | tied_B | 3 | +0.037587 | +0.009816 | +0.037631 | +0.000783 | +0.038514 | +0.009597 |

## Gains by seed

| Schedule | Model | Seed | All 4 | All 8 | Prose 4 | Prose 8 | QA 4 | QA 8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tied64 | tied_B | 101 | +0.068596 | +0.040020 | +0.030497 | -0.001468 | +0.072233 | +0.039790 |
| tied64 | tied_B | 202 | +0.042186 | +0.011073 | +0.025410 | +0.000120 | +0.045338 | +0.011195 |
| tied64 | tied_B | 303 | +0.039344 | +0.011429 | +0.024864 | +0.000084 | +0.041538 | +0.011021 |
| tied64 | tied_signed | 101 | +0.214031 | +0.126152 | +0.240157 | +0.006298 | +0.212009 | +0.127269 |
| tied64 | tied_signed | 202 | +0.226478 | +0.147502 | +0.229331 | +0.006694 | +0.226528 | +0.146965 |
| tied64 | tied_signed | 303 | +0.183995 | +0.095905 | +0.192368 | +0.005288 | +0.182569 | +0.093001 |
| mixed64 | C | 101 | +0.031732 | +0.000070 | +0.022087 | +0.000439 | +0.034449 | +0.000419 |
| mixed64 | C | 202 | +0.039704 | +0.006335 | +0.027950 | -0.000155 | +0.042498 | +0.006281 |
| mixed64 | C | 303 | +0.029134 | +0.003572 | +0.021586 | +0.001384 | +0.030221 | +0.003770 |
| mixed64 | signed | 101 | +0.284837 | +0.172793 | +0.392410 | +0.012768 | +0.274764 | +0.173856 |
| mixed64 | signed | 202 | +0.281138 | +0.175597 | +0.364300 | +0.014641 | +0.273246 | +0.173026 |
| mixed64 | signed | 303 | +0.290842 | +0.188252 | +0.374140 | +0.012991 | +0.284735 | +0.192004 |
| growing64 | signed | 101 | +0.273119 | +0.180342 | +0.326337 | +0.014964 | +0.268048 | +0.179915 |
| growing64 | signed | 202 | +0.282451 | +0.186713 | +0.345786 | +0.012613 | +0.276013 | +0.186414 |
| growing64 | signed | 303 | +0.301221 | +0.183377 | +0.345013 | +0.010927 | +0.298470 | +0.184807 |
| growing64 | B | 101 | +0.035467 | +0.004131 | +0.023235 | +0.000758 | +0.038639 | +0.004492 |
| growing64 | B | 202 | +0.055036 | +0.009981 | +0.016241 | +0.001087 | +0.060495 | +0.009493 |
| growing64 | B | 303 | +0.047677 | +0.010165 | +0.018155 | -0.000171 | +0.052062 | +0.009928 |
| growing64 | C | 101 | +0.043958 | +0.003550 | +0.011585 | +0.000470 | +0.049035 | +0.003483 |
| growing64 | C | 202 | +0.047232 | +0.005821 | +0.020176 | +0.000443 | +0.051648 | +0.005840 |
| growing64 | C | 303 | +0.031796 | +0.002452 | +0.021305 | +0.001433 | +0.034316 | +0.002706 |
| growing64 | A | 101 | +0.039988 | +0.005912 | +0.023638 | +0.000461 | +0.042599 | +0.004330 |
| growing64 | A | 202 | +0.048828 | +0.010381 | +0.029822 | +0.001463 | +0.051697 | +0.008395 |
| growing64 | A | 303 | +0.051122 | +0.002009 | +0.034344 | +0.000424 | +0.055051 | +0.002067 |
| mixed_tied64 | tied_B | 101 | +0.041258 | +0.016503 | +0.042083 | +0.001332 | +0.041470 | +0.016187 |
| mixed_tied64 | tied_B | 202 | +0.041437 | +0.006021 | +0.040876 | +0.000603 | +0.043020 | +0.006052 |
| mixed_tied64 | tied_B | 303 | +0.030065 | +0.006925 | +0.029934 | +0.000413 | +0.031052 | +0.006553 |

## Sensitivity to a different prefix

For each target use the inverse cycle to find the replacement prefix with the same suffix. Exclude exact prefix duplicates here only. Report the fraction of top predictions that change and the mean absolute shift in probability of the original gold token on prose. This measures sensitivity regardless of whether it helps. Both use the same saved forward scores as the gain calculation.

| Schedule | Model | All flip 4 | All flip 8 | Prose flip 4 | Prose flip 8 | Prose Δp 4 | Prose Δp 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| tied64 | tied_B | 25.609% | 19.979% | 24.607% | 11.200% | 3.065% | 3.010% |
| tied64 | tied_signed | 32.013% | 27.581% | 33.821% | 15.467% | 9.354% | 5.780% |
| mixed64 | C | 17.600% | 10.978% | 15.000% | 3.733% | 2.857% | 1.656% |
| mixed64 | signed | 29.353% | 23.972% | 34.155% | 11.200% | 12.717% | 4.424% |
| growing64 | signed | 29.602% | 24.959% | 33.952% | 11.733% | 11.982% | 4.949% |
| growing64 | B | 24.683% | 19.298% | 19.964% | 6.933% | 2.178% | 2.419% |
| growing64 | C | 18.326% | 11.291% | 16.369% | 6.400% | 2.597% | 2.516% |
| growing64 | A | 22.418% | 16.591% | 16.214% | 5.867% | 2.542% | 2.254% |
| mixed_tied64 | tied_B | 22.961% | 16.827% | 24.238% | 10.667% | 3.488% | 3.160% |

## Interpretation and verification

The 4-token and 8-token columns cover different subsets. Repeated phrases, QA prompts, punctuation and templates dominate the matches. QA includes the question. Even a token immediately before the suffix can explain a gain. This fixed permutation of correlated tokens cannot establish general reasoning, reliable long-range recall or story quality. Logit confidence can change the magnitude of gain.

All 12 growing64 checkpoints reproduced the [original analysis](../long_context/README.md) with a maximum absolute discrepancy of 0. The original label counts and controls also matched. Previous checkpoint hashes match the recorded final exam. Newly available mixed_tied64 checkpoints use their own stage metadata and hashes. Incomplete seed sets are provisional. No test tokens were scored.

[Detailed results](summary.json) · [Scorer](../../context_v2.py)

To include completed checkpoints, run from the project root.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m positive_lab.context_v2

Append `--verify` to check saved results without model inference.
