# How much does a word depend on four coordinates?

**0 of 25 nouns** met the primary criterion in at least four of five positive sentence runs. The signed result was **0 of 25**. The test concerns the content vector after retrieval, immediately before normalization and decoding. It cannot identify the mechanism that located the owner.

For each noun and checkpoint we ranked 48 coordinates on validation by the noun’s excess mean squared activity. We removed the top four or a disjoint set matched on pooled validation activity, normalized again and predicted among all 62 words. Both edits were applied to every test prompt before using the gold answer. Each run reuses the same 2,700 questions in 450 scenes. Original predictions and complete-scene counts matched the saved scope evaluation.

A noun qualifies if recall falls at least 50 percentage points, accuracy on other answers falls at most 5 points and recall drops at least 25 points more than with the matched edit. The additional close-match count requires the energy mismatch to be at most 10% in the same four or more runs.

## Prediction changes

Drops are percentage points. Each noun and each seed receives equal weight. Other includes prompts where the noun is present as a distractor. Absent excludes every scene mentioning that noun. Only the four-coordinate comparison is primary.

| Model | Count removed | Clean recall | Target drop | Control target drop | Other drop | Control other drop | Absent drop | Repeatable | Also close |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| positive_sentence | 4 | 100.00% | +39.90 | +0.00 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 |
| signed_sentence | 4 | 100.00% | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 |
| positive_sentence | 1 | 100.00% | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 |
| signed_sentence | 1 | 100.00% | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 |
| positive_sentence | 8 | 100.00% | +100.00 | +0.00 | +0.00 | +0.13 | +0.00 | 25/25 | 25/25 |
| signed_sentence | 8 | 100.00% | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 |
| positive_sentence | 12 | 100.00% | +100.00 | +0.00 | +0.08 | +0.81 | +0.08 | 25/25 | 24/25 |
| signed_sentence | 12 | 100.00% | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 |

## Activity and control quality

Energy removed is the fraction of squared read magnitude removed on target prompts. Logit loss is the mean decrease in the target word’s score. Neither alone counts as a wrong answer. The mismatch divides summed absolute differences in validation mean squares by the average of both sets’ totals. There are 125 noun-by-seed comparisons per row.

| Model | Removed | Energy removed | Control energy | Logit loss | Top word changed | Median mismatch | Worst mismatch | Close |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| positive_sentence | 4 | 63.08% | 3.26% | 7.760 | 39.90% | 1.56% | 18.05% | 124/125 |
| signed_sentence | 4 | 25.88% | 7.14% | 2.422 | 0.00% | 0.78% | 11.19% | 124/125 |
| positive_sentence | 1 | 21.84% | 2.13% | 2.223 | 0.00% | 0.88% | 19.28% | 123/125 |
| signed_sentence | 1 | 8.15% | 2.02% | 0.742 | 0.00% | 0.38% | 11.25% | 124/125 |
| positive_sentence | 8 | 90.23% | 2.04% | 13.258 | 100.00% | 2.15% | 12.70% | 124/125 |
| signed_sentence | 8 | 43.37% | 11.39% | 4.310 | 0.00% | 0.94% | 6.62% | 125/125 |
| positive_sentence | 12 | 96.50% | 1.13% | 15.857 | 100.00% | 4.88% | 18.33% | 115/125 |
| signed_sentence | 12 | 57.24% | 14.54% | 6.025 | 0.00% | 1.42% | 6.81% | 125/125 |

## Every seed at four coordinates

| Model | Seed | Target drop, pp | Control drop, pp | Other drop, pp | Qualifying nouns | Also close | Distinct coordinates used |
|---|---:|---:|---:|---:|---:|---:|---:|
| positive_sentence | 331 | +31.88 | +0.00 | +0.00 | 8/25 | 8/25 | 46/48 |
| positive_sentence | 347 | +38.90 | +0.00 | +0.00 | 9/25 | 8/25 | 46/48 |
| positive_sentence | 359 | +47.61 | +0.00 | +0.00 | 11/25 | 11/25 | 45/48 |
| positive_sentence | 373 | +52.78 | +0.00 | +0.00 | 13/25 | 13/25 | 46/48 |
| positive_sentence | 389 | +28.30 | +0.00 | +0.00 | 7/25 | 7/25 | 44/48 |
| signed_sentence | 331 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 | 45/48 |
| signed_sentence | 347 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 | 46/48 |
| signed_sentence | 359 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 | 48/48 |
| signed_sentence | 373 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 | 46/48 |
| signed_sentence | 389 | +0.00 | +0.00 | +0.00 | 0/25 | 0/25 | 45/48 |

## Which nouns repeat?

Each cell gives qualifying runs out of five, followed by the number that also pass the match check in parentheses. These counts concern four-coordinate masks.

| Noun | Positive | Signed |
|---|---:|---:|
| apple | 3 (3) | 0 (0) |
| pear | 0 (0) | 0 (0) |
| orange | 2 (2) | 0 (0) |
| carrot | 3 (3) | 0 (0) |
| plum | 2 (2) | 0 (0) |
| peach | 3 (3) | 0 (0) |
| cherry | 1 (1) | 0 (0) |
| lemon | 3 (3) | 0 (0) |
| fig | 2 (2) | 0 (0) |
| mango | 2 (2) | 0 (0) |
| banana | 2 (2) | 0 (0) |
| grape | 1 (1) | 0 (0) |
| ball | 2 (1) | 0 (0) |
| cup | 3 (3) | 0 (0) |
| bell | 2 (2) | 0 (0) |
| pen | 1 (1) | 0 (0) |
| key | 2 (2) | 0 (0) |
| ribbon | 3 (3) | 0 (0) |
| hat | 2 (2) | 0 (0) |
| ring | 1 (1) | 0 (0) |
| shell | 3 (3) | 0 (0) |
| toy | 2 (2) | 0 (0) |
| book | 2 (2) | 0 (0) |
| coin | 1 (1) | 0 (0) |
| spoon | 0 (0) | 0 (0) |

Pooled activity matching leaves decoder directions and noun-specific activity uncontrolled. Masks can overlap across words. Coordinates have no common indexing across seeds. The signed model also permits a joint rotation of content vectors and decoder that preserves predictions. An effect establishes dependence on a particular readout representation in this structured task. It cannot establish a dedicated semantic neuron or transfer to ordinary language.

[Frozen plan](../../WORD_UNITS.md) · [Script](../../word_units.py) · [Per-noun scores, selected indices, controls and hashes](results.json)
