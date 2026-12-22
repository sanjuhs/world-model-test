# What makes the model choose the other item?

The owner swap changes two names while both items and the question stay in place. We ran two interventions on the [20 frozen primary models](../primary48). The first tests which item receives attention. The second tests whether a small group of units helps a specific item win. This exploratory analysis uses the existing [paired benchmark](../../../curriculum/binding.py) and [primary protocol](../../PROTOCOL.md).

## Change only the allocation of attention

For each prompt, take its partner with the owners exchanged. At the final query in block two, copy the partner’s **relative split** of attention between noun slots 3 and 8. Each head keeps its original combined weight on those slots. The earlier states, value vectors, other edges and all parameters stay fixed. Recompute the final query’s attention output, feedforward network and 50-way prediction.

We first choose the head with the larger mean drop in answer-minus-distractor logit margin on validation. We apply the same intervention to each head separately and then to both. The **same-slot control** borrows the split from a different queried owner with the same ordered nouns and same answer slot. Each donor is used once, rotating the 20 query names within each group. The **owner control** transfers the partner’s allocation between name slots 0 and 5 instead. Both controls in the table act on both heads.

All percentages in the first table average five seeds equally, including stalls. Each seed sees 2,000 prompts. Accuracy columns use unrestricted top predictions. Reversal requires both prompts of a group to start correct and both to end on their distractors. Its denominator is all 1,000 groups per seed.

| Model | Clean accuracy | Selected head accuracy | Other head accuracy | Both heads accuracy | Both choose distractor¹ | Both choose unrelated¹ | Groups reversed | Same-slot accuracy | Owner control accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| signed | 99.12% | 31.27% | 84.18% | 18.49% | 80.61% | 0.90% | 79.02% | 99.08% | 99.12% |
| A | 69.44% | 49.14% | 49.54% | 30.23% | 69.44% | 0.33% | 39.12% | 69.37% | 69.44% |
| B | 69.55% | 39.10% | 60.23% | 30.36% | 69.54% | 0.10% | 39.14% | 69.48% | 69.55% |
| C | 99.99% | 30.78% | 65.23% | 0.00% | 100.00% | 0.00% | 99.98% | 99.99% | 99.99% |

¹ These are individual prediction rates after patching both heads. An unrelated prediction is any of the other 48 tokens.

Across C’s five seeds, **10,000 of 10,000 predictions chose the distractor** after patching both heads. The model started with 9,999 correct and had 9,999 correct under the same-slot control. These are repeated evaluations of the same 2,000 prompts. The allocation can steer which item wins on this template. The patch uses a real prompt with the opposite answer, so the intervention itself supplies information about that answer. The result leaves open how the model first located the owner.

Perturbation sizes differ. For C the summed attention mass moved across both heads averaged 1.889 out of 2 in the swap, 0.076 in the same-slot control and 0.002 in the owner control. Each head’s contribution is half the absolute change summed across its edges. Small control effects can reflect small edits. A model can also use information already in its values or residual stream.

## Silence four feedforward units at the query

For every noun separately, rank final-block units by the difference in mean activity when that noun is the answer versus the distractor, divided by the unit’s overall validation standard deviation. Each condition has 80 validation prompts. Exclude standard deviations below 0.000001 and select the four largest contrasts. For B, silence units after divisive competition. For all models apply the mask immediately before the feedforward output projection. Recompute the residual normalization and readout.

Apply every noun’s mask to every test prompt. Each prompt contributes one answer mask, one distractor mask and all 23 masks for nouns absent from that prompt. The three conditions have **the same distribution of masks and prompts**. The control preserves unit identities and ablation counts in aggregate. Sets may overlap and activation magnitudes can differ. The four units represent 4 of 96 in signed, A and B and 4 of 240 in C.

Margin drop equals the clean answer-minus-distractor logit gap minus the intervened gap. A positive drop weakens the answer relative to the distractor. Specificity is the answer-mask drop minus the absent-mask drop.

| Model | Answer drop | Distractor drop | Absent drop | Specificity | Answer mask accuracy | Distractor mask accuracy | Absent mask accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed | 0.126 | -0.046 | 0.004 | 0.122 | 99.10% | 99.13% | 99.13% |
| A | 0.907 | -0.302 | 0.002 | 0.905 | 67.54% | 68.15% | 69.43% |
| B | 0.428 | -0.212 | -0.001 | 0.429 | 68.48% | 70.25% | 69.51% |
| C | 0.609 | -0.296 | 0.002 | 0.607 | 99.99% | 100.00% | 99.99% |

For C the answer mask lowered the answer logit by 0.298 and raised the distractor logit by 0.312 on average. Accuracy remained 99.99%. The units influence the score gap. Correct predictions survive the intervention at almost the same rate. These results give limited evidence for a necessary, dedicated concept unit. The readout and normalization can contribute to the change.

## Every seed

Head IDs start at zero. Positive nouns counts the nouns whose own mask hurts the margin more when that noun is the answer than when it is absent. Each noun has only two held-out partners. These counts are descriptive and the observations share words and checkpoints.

| Model | Seed | Head | Clean accuracy | Both heads accuracy | Groups reversed | Same-slot accuracy | MLP specificity | Positive nouns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| signed | 17 | 1 | 99.90% | 0.10% | 99.80% | 99.90% | 0.131 | 21/25 |
| signed | 29 | 0 | 95.90% | 3.00% | 91.50% | 95.75% | 0.007 | 13/25 |
| signed | 41 | 0 | 100.00% | 0.00% | 100.00% | 100.00% | 0.182 | 23/25 |
| signed | 53 | 0 | 99.95% | 0.05% | 99.90% | 99.90% | 0.127 | 19/25 |
| signed | 67 | 1 | 99.85% | 89.30% | 3.90% | 99.85% | 0.164 | 22/25 |
| A | 17 | 0 | 50.05% | 49.95% | 0.10% | 49.95% | -0.047 | 10/25 |
| A | 29 | 0 | 50.00% | 50.00% | 0.00% | 50.00% | -0.062 | 6/25 |
| A | 41 | 1 | 49.25% | 49.30% | 0.00% | 49.35% | -0.037 | 10/25 |
| A | 53 | 0 | 99.25% | 0.80% | 98.10% | 99.10% | 2.463 | 24/25 |
| A | 67 | 1 | 98.65% | 1.10% | 97.40% | 98.45% | 2.211 | 25/25 |
| B | 17 | 0 | 50.00% | 49.80% | 0.00% | 49.85% | 0.048 | 18/25 |
| B | 29 | 0 | 49.85% | 49.85% | 0.00% | 49.75% | 0.016 | 11/25 |
| B | 41 | 1 | 98.30% | 1.65% | 96.60% | 98.35% | 1.183 | 25/25 |
| B | 53 | 1 | 99.60% | 0.45% | 99.10% | 99.45% | 0.913 | 25/25 |
| B | 67 | 1 | 50.00% | 50.05% | 0.00% | 50.00% | -0.016 | 7/25 |
| C | 17 | 1 | 99.95% | 0.00% | 99.90% | 99.95% | 0.611 | 25/25 |
| C | 29 | 1 | 100.00% | 0.00% | 100.00% | 100.00% | 0.486 | 24/25 |
| C | 41 | 1 | 100.00% | 0.00% | 100.00% | 100.00% | 0.648 | 25/25 |
| C | 53 | 0 | 100.00% | 0.00% | 100.00% | 100.00% | 0.675 | 25/25 |
| C | 67 | 1 | 100.00% | 0.00% | 100.00% | 100.00% | 0.616 | 25/25 |

## Reproduce and audit

Run this command in the project root with the primary checkpoints present.

```sh
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -B -m positive_lab.mechanism
```

[Source](../../mechanism.py) · [Raw results](results.json)

Selection uses only validation, with 25 different noun pairs from the 25 test pairs. Test labels identify the scoring conditions. The experiment makes no training updates. The script checks donor alignment, mask balance, recorded clean accuracy and paired accuracy. It compares unmodified attention and feedforward replays with ordinary inference and checks one masked replay per checkpoint against a direct masked forward pass on 64 prompts. Maximum absolute logit discrepancy across these checks was 0.

The JSON records model and source hashes, validation rankings for the selected units, both head effects on validation, per-seed controls and per-noun mask outcomes. All rates use the full indicated denominator. The fixed vocabulary, sentence pattern and noun positions limit what this can say about transfer to a new setting.
