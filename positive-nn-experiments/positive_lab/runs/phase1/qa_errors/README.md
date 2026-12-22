# Where do v2 answers go wrong?

Each row scores the same **636 validation prompts in 306 families**. Each family holds the question fixed, changes the passage and has two or four distinct answers. Greedy success requires every token of the reference through punctuation and the end marker.

| Training | Model | Seed | Correct | Other family answer | Outside | Same answer /306 | Choice families | Greedy families | Both methods |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | Semi | 101 | 13 | 31 | 592 | 6 | 3 (0.98%) | 0 (0.00%) | 0 |
| v1 | Semi | 202 | 7 | 13 | 616 | 3 | 1 (0.33%) | 0 (0.00%) | 0 |
| v1 | Semi | 303 | 10 | 24 | 602 | 7 | 5 (1.63%) | 0 (0.00%) | 0 |
| v1 | Transformer | 101 | 6 | 7 | 623 | 3 | 3 (0.98%) | 0 (0.00%) | 0 |
| v1 | Transformer | 202 | 11 | 29 | 596 | 8 | 5 (1.63%) | 0 (0.00%) | 0 |
| v1 | Transformer | 303 | 9 | 16 | 611 | 8 | 5 (1.63%) | 0 (0.00%) | 0 |
| v2 | Semi | 101 | 85 | 102 | 449 | 77 | 3 (0.98%) | 0 (0.00%) | 0 |
| v2 | Semi | 202 | 75 | 96 | 465 | 63 | 6 (1.96%) | 0 (0.00%) | 0 |
| v2 | Semi | 303 | 80 | 99 | 457 | 67 | 10 (3.27%) | 0 (0.00%) | 0 |
| v2 | Signed ReLU | 101 | 77 | 104 | 455 | 68 | 18 (5.88%) | 0 (0.00%) | 0 |
| v2 | Signed ReLU | 202 | 90 | 90 | 456 | 72 | 10 (3.27%) | 1 (0.33%) | 1 |
| v2 | Signed ReLU | 303 | 56 | 79 | 501 | 49 | 5 (1.63%) | 0 (0.00%) | 0 |
| v2 | Transformer | 101 | 83 | 106 | 447 | 75 | 4 (1.31%) | 1 (0.33%) | 0 |
| v2 | Transformer | 202 | 76 | 86 | 474 | 62 | 7 (2.29%) | 0 (0.00%) | 0 |
| v2 | Transformer | 303 | 71 | 87 | 478 | 61 | 6 (1.96%) | 2 (0.65%) | 2 |

The first three counts partition the prompts. “Other family answer” means the greedy answer was correct for a different passage in that family. “Outside” includes any mismatch with all candidate suffixes, even a different ending or a paraphrase. The text of those responses is unknown. “Same answer” counts only a single recognized answer repeated on every edit.

Choice compares the total log probabilities of all family answers, including the end marker. The model never sees an answer list. Choice and greedy family counts require every variant to be correct, out of 306. “Both methods” counts the intersection of those successes.

## Paired changes from v1 to v2 training

| Model | Seed | Correct | Other family answer | Outside | Same answer | Choice families | Greedy families |
|---|---:|---:|---:|---:|---:|---:|---:|
| Semi | 101 | +72 | +71 | -143 | +71 | +0 | +0 |
| Semi | 202 | +68 | +83 | -151 | +60 | +5 | +0 |
| Semi | 303 | +70 | +75 | -145 | +60 | +5 | +0 |
| Transformer | 101 | +77 | +99 | -176 | +72 | +1 | +1 |
| Transformer | 202 | +65 | +57 | -122 | +54 | +2 | +0 |
| Transformer | 303 | +62 | +71 | -133 | +53 | +1 | +2 |

Each difference is v2-trained minus v1-trained on the identical v2 prompts. The runs share seeds but differ in training corpus, update count and initial token biases. Signed ReLU has no v1 reference. These are descriptive checks.

The [JSON](results.json) includes per-source counts, matched prompt transitions (rows v1 and columns v2) and links to per-family predictions. Each candidate index refers to the listed answer order. A null greedy index means no complete match.

Run `.venv/bin/python -B -m positive_lab.phase1_qa_errors --recompute` from `positive-nn-experiments`. [Scoring code](../../../phase1_qa_errors.py)
