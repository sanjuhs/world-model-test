# Does context still help when the last four or eight tokens are identical?

This secondary analysis follows the [one-token probe](../context_check/README.md).
Run from the repository root to evaluate all available growing64 checkpoints.
Unchanged checkpoints reuse cached scores.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B -m positive_lab.long_context

Every checkpoint sees the same four validation lessons. Within a source, lesson,
mode, window position and exact ordered suffix, shuffle the occurrences with seed
84137 and move each next-token label one place around the cycle. Exclude singleton
groups and require at least one input before the matched suffix. No occurrence maps
to itself. Keep identical labels and identical prefixes in every reported mean.
Coverage uses all scored validation targets as the denominator.

| Last tokens | Matched | Coverage | Groups | Same full prefix | Same label | Different label | Suffix-only gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 91,074 | 35.5% | 23,341 | 18.9% | 77.0% | 20,991 | 0.0 |
| 8 | 45,429 | 17.7% | 14,393 | 15.2% | 81.2% | 8,563 | 0.0 |

For each suffix length an add-one count model fitted to stage 1 training records
using only those tokens has exactly the same sorted loss values before and after
permutation. Gain is permuted minus actual mean negative log probability in nats
per matched token. Positive values favor the actual earlier prefix. The JSON
includes per-mode and per-lesson estimates and high-margin flips.

| Stage | Model | Seed | Last 4 gain | Last 8 gain | Last 4 prose | Last 8 prose | Last 4 QA | Last 8 QA |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | A | 101 | 0.00230 | 0.00039 | 0.00412 | 0.00009 | 0.00214 | 0.00040 |
| 1 | A | 202 | 0.00173 | -0.00000 | 0.00384 | 0.00040 | 0.00154 | -0.00003 |
| 1 | A | 303 | 0.00363 | -0.00001 | 0.00373 | 0.00016 | 0.00383 | 0.00004 |
| 1 | B | 101 | 0.00177 | 0.00035 | 0.00674 | -0.00072 | 0.00128 | 0.00051 |
| 1 | B | 202 | 0.00066 | 0.00019 | 0.00551 | 0.00009 | 0.00016 | 0.00022 |
| 1 | B | 303 | 0.00201 | 0.00021 | 0.00264 | -0.00032 | 0.00206 | 0.00017 |
| 1 | C | 101 | 0.00198 | 0.00036 | 0.00208 | 0.00010 | 0.00205 | 0.00036 |
| 1 | C | 202 | 0.00196 | 0.00014 | -0.00168 | -0.00070 | 0.00244 | 0.00019 |
| 1 | C | 303 | 0.00134 | 0.00057 | 0.00211 | -0.00041 | 0.00133 | 0.00062 |
| 1 | signed | 101 | 0.05230 | 0.02816 | 0.10905 | 0.00264 | 0.04746 | 0.02845 |
| 1 | signed | 202 | 0.07206 | 0.04503 | 0.09757 | 0.00605 | 0.07090 | 0.04543 |
| 1 | signed | 303 | 0.05079 | 0.01773 | 0.10916 | 0.00128 | 0.04562 | 0.01681 |
| 2 | A | 101 | 0.01642 | 0.00378 | 0.01941 | -0.00006 | 0.01671 | 0.00402 |
| 2 | A | 202 | 0.02519 | -0.00021 | 0.00705 | -0.00102 | 0.02869 | 0.00002 |
| 2 | A | 303 | 0.01617 | 0.00140 | 0.01247 | 0.00088 | 0.01762 | 0.00183 |
| 2 | B | 101 | 0.00660 | 0.00161 | 0.01414 | -0.00019 | 0.00613 | 0.00170 |
| 2 | B | 202 | 0.01910 | 0.00140 | 0.01813 | 0.00057 | 0.02022 | 0.00132 |
| 2 | B | 303 | 0.01075 | 0.00312 | 0.01048 | 0.00062 | 0.01099 | 0.00316 |
| 2 | C | 101 | 0.01805 | 0.00040 | 0.00960 | 0.00059 | 0.02008 | 0.00058 |
| 2 | C | 202 | 0.01558 | 0.00150 | 0.00618 | -0.00013 | 0.01715 | 0.00154 |
| 2 | C | 303 | 0.01266 | 0.00126 | 0.00957 | -0.00053 | 0.01374 | 0.00152 |
| 2 | signed | 101 | 0.16365 | 0.11287 | 0.20381 | 0.00428 | 0.16161 | 0.11453 |
| 2 | signed | 202 | 0.16372 | 0.11172 | 0.16894 | 0.00683 | 0.16695 | 0.11502 |
| 2 | signed | 303 | 0.14422 | 0.08730 | 0.17382 | 0.00490 | 0.14527 | 0.09139 |
| 3 | A | 101 | 0.04694 | 0.00530 | 0.03597 | 0.00081 | 0.05026 | 0.00589 |
| 3 | A | 202 | 0.04064 | 0.00518 | 0.02861 | 0.00087 | 0.04416 | 0.00510 |
| 3 | A | 303 | 0.03833 | 0.00078 | 0.02635 | 0.00116 | 0.04145 | 0.00074 |
| 3 | B | 101 | 0.03138 | 0.00218 | 0.03390 | 0.00146 | 0.03257 | 0.00240 |
| 3 | B | 202 | 0.04752 | 0.00713 | 0.02095 | 0.00188 | 0.05265 | 0.00699 |
| 3 | B | 303 | 0.03414 | 0.00777 | 0.01813 | -0.00007 | 0.03774 | 0.00856 |
| 3 | C | 101 | 0.04160 | 0.00141 | 0.01503 | 0.00010 | 0.04646 | 0.00153 |
| 3 | C | 202 | 0.03887 | 0.00500 | 0.01726 | 0.00113 | 0.04292 | 0.00540 |
| 3 | C | 303 | 0.02828 | 0.00264 | 0.02269 | 0.00105 | 0.02999 | 0.00299 |
| 3 | signed | 101 | 0.22639 | 0.15042 | 0.26480 | 0.00929 | 0.22197 | 0.14843 |
| 3 | signed | 202 | 0.23553 | 0.16833 | 0.26890 | 0.01063 | 0.23315 | 0.16786 |
| 3 | signed | 303 | 0.25580 | 0.15488 | 0.27299 | 0.00689 | 0.25589 | 0.15595 |
| 4 | A | 101 | 0.03999 | 0.00591 | 0.02364 | 0.00046 | 0.04260 | 0.00433 |
| 4 | A | 202 | 0.04883 | 0.01038 | 0.02982 | 0.00146 | 0.05170 | 0.00839 |
| 4 | A | 303 | 0.05112 | 0.00201 | 0.03434 | 0.00042 | 0.05505 | 0.00207 |
| 4 | B | 101 | 0.03547 | 0.00413 | 0.02324 | 0.00076 | 0.03864 | 0.00449 |
| 4 | B | 202 | 0.05504 | 0.00998 | 0.01624 | 0.00109 | 0.06050 | 0.00949 |
| 4 | B | 303 | 0.04768 | 0.01016 | 0.01815 | -0.00017 | 0.05206 | 0.00993 |
| 4 | C | 101 | 0.04396 | 0.00355 | 0.01159 | 0.00047 | 0.04904 | 0.00348 |
| 4 | C | 202 | 0.04723 | 0.00582 | 0.02018 | 0.00044 | 0.05165 | 0.00584 |
| 4 | C | 303 | 0.03180 | 0.00245 | 0.02130 | 0.00143 | 0.03432 | 0.00271 |
| 4 | signed | 101 | 0.27312 | 0.18034 | 0.32634 | 0.01496 | 0.26805 | 0.17991 |
| 4 | signed | 202 | 0.28245 | 0.18671 | 0.34579 | 0.01261 | 0.27601 | 0.18641 |
| 4 | signed | 303 | 0.30122 | 0.18338 | 0.34501 | 0.01093 | 0.29847 | 0.18481 |

## Interpretation limits

The longer suffixes select different, increasingly repetitive subsets. Comparing
gain sizes across columns cannot isolate how much context is used at each distance.
Identical labels contribute exactly zero loss difference. An input nine tokens back
can drive the eight-token result. Template structure and repeated text can explain
it. A positive result alone cannot demonstrate reasoning or sustained retrieval.
QA scores include prompts and answers. The earlier checkpoints encounter validation
lessons beyond their training stage. This is one permutation with correlated tokens,
and the control verifies invariance only. No test split was used.
