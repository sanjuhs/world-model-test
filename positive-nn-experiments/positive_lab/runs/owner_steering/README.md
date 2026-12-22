# Redirecting a question before looking up the answer

**5/5 dense nonnegative models passed.** The [fixed criterion](../../OWNER_STEERING.md) required four runs. Each needed to redirect at least 90% of paired stories and beat the rotated control by 50 percentage points.

We added a fixed direction from the learned name key to the question vector. Eight of its 48 entries were nonzero. We then recomputed attention and let the model choose from all 62 words. No object labels entered the edit. The target person was supplied explicitly.

> Nina put away the banana. Kai lifted the bell. Hugo lifted the apple. item handled by Hugo
>
> Kai put away the banana. Nina lifted the bell. Hugo lifted the apple. item handled by Hugo

First generated pair, steering toward **Nina**. The first dense nonnegative model answered **apple / apple** before the edit and **banana / bell** after it. That person’s items were **banana / bell**.

## Primary result by seed

All 500 pairs count, including any clean errors. A redirection requires both original answers correct and both new answers to follow the target person. The two stories exchange that person and a third person. The question and its correct answer stay unchanged. The last column counts pairs that stayed correct when we boosted a name absent from both stories.

| Seed | Clean correct | Direct substitution | Eight entries | Rotated | Absent name, retained |
|---|---:|---:|---:|---:|---:|
| 401 | 500 | 500 | 489 | 23 | 479 |
| 419 | 500 | 500 | 477 | 6 | 483 |
| 431 | 500 | 500 | 486 | 17 | 471 |
| 443 | 500 | 500 | 487 | 22 | 469 |
| 457 | 500 | 500 | 484 | 26 | 478 |

## Mean paired redirection by condition

Every row averages five seeds. The main addition has length two before the combined query is normalized. Changing the dose holds eight coordinates fixed. Direct substitution changes the name in the question. A separate check verified that the recomputation reproduces the original model on both untouched and directly substituted inputs.

| Initializer and update | Four | Eight | All 48 | Rotated | Dose 0.5 | Dose 1 | Direct | Absent name, retained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_projected | 75.12% | 96.92% | 100.00% | 3.76% | 0.00% | 15.40% | 100.00% | 95.20% |
| dense_free | 74.12% | 94.44% | 100.00% | 3.72% | 0.00% | 22.64% | 100.00% | 87.48% |
| sparse_projected | 96.64% | 99.88% | 100.00% | 2.56% | 0.00% | 59.60% | 100.00% | 95.40% |
| sparse_free | 98.44% | 99.84% | 100.00% | 3.76% | 0.08% | 84.60% | 100.00% | 88.04% |

## Limits

This is a deliberately wrong answer to the original question. The model has an explicit name slot. The direction comes from the named person’s own key and is reused across different objects. Rotation preserves the added vector’s length and values. It need not preserve alignment with the original question or displacement after normalization. The saved results include the mean displacement for every run. Signed models keep the signs of the selected entries.

This tests whether a known key can redirect a specialized lookup. It cannot establish a dedicated neuron for a concept, spontaneous reasoning, or transfer to ordinary language models.

[Fixed protocol](../../OWNER_STEERING.md) · [All seeds and hashes](summary.json) · [Predictions](predictions.npz) · [Paired generator](../../../curriculum/owner_steering.py) · [Source](../../owner_steering.py)
