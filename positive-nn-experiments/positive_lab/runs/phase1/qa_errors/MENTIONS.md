# Do candidate rankings change when the answer changes?

This exploratory check reuses the nine frozen v2 validation predictions. The two or four candidate answers are the same within each family. We rank complete suffixes including the end marker under each passage. The question stays fixed. Scores are pooled over three models and three seeds on the same 306 families.

The same candidate ranked first for every version in 2,610 of 2,754 family evaluations (94.8%).

## When both answer words appear in the same order

Keep a pair when both answers are single alphabetic words after removing the optional leading “The” and the period. Each word must appear exactly once in each passage, with the same relative order in both. Match case-insensitive alphabetic words before the question. This selects 200 of 306 families.

First and last count the same candidate preferred on both versions by its position among the two mentions. Correct and reversed require a different preference on each version. The final column counts both answers correct in unconstrained greedy generation.

| Model | Seed | Constant /306 | First /200 | Last /200 | Correct /200 | Reversed /200 | Generated /200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| semi_nonnegative | 101 | 297 | 93 | 103 | 2 | 2 | 0 |
| semi_nonnegative | 202 | 289 | 101 | 93 | 1 | 5 | 0 |
| semi_nonnegative | 303 | 290 | 102 | 88 | 5 | 5 | 0 |
| relu_signed | 101 | 276 | 78 | 108 | 7 | 7 | 0 |
| relu_signed | 202 | 286 | 79 | 111 | 6 | 4 | 1 |
| relu_signed | 303 | 295 | 87 | 106 | 5 | 2 | 0 |
| true_transformer | 101 | 293 | 82 | 110 | 3 | 5 | 1 |
| true_transformer | 202 | 289 | 81 | 109 | 4 | 6 | 0 |
| true_transformer | 303 | 295 | 94 | 100 | 5 | 1 | 2 |
| Pooled | All | 2610 | 797 | 928 | 38 | 37 | 4 |

The pooled row uses 2,754 family evaluations and 1,800 eligible pair evaluations. It cannot identify the cause of stable rankings. An unchanged winner can hide some movement in log probability. This analysis was added after inspecting the results and has no role in deciding whether to scale.

[Counts and eligible family IDs](mentions.json) · [Analysis code](../../../phase1_mentions.py)
