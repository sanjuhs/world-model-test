# Does keeping the weights nonnegative change word selectivity?

**With dense positive starts, 9/25 nouns passed under projection and 0/25 under free updates.** The difference was +9 nouns. The primary test removed eight of 48 coordinates and required a pass in at least four of five seeds. This mask size was a follow-up to a secondary result in the [earlier audit](../../WORD_UNITS.md). We froze it for [this fresh comparison](../../INIT_CONTROL.md).

All four cells used the same sentence memory and the same example order within each seed. Each projected and free pair started with identical parameters. Projected training floored matrix entries before column normalization. Free training allowed negative entries. Both kept scalar bounds. Dense uses absolute Gaussian entries. Sparse uses the earlier 12% random base density with a positive background and a boosted entry per column. Both start positive.

## Clean performance and negative weights

Each seed uses all 2,700 questions across 450 three-owner scenes. A complete scene requires six correct answers. Negative counts cover the final key, value and decoder matrices, with 8,928 entries per run.

| Cell | Mean accuracy | Lowest accuracy | Mean complete scenes | Lowest scenes | Negative entries, min–max |
|---|---:|---:|---:|---:|---:|
| dense_projected | 100.00% | 100.00% | 100.00% | 100.00% | 0–0 |
| dense_free | 100.00% | 100.00% | 100.00% | 100.00% | 2,800–2,856 |
| sparse_projected | 100.00% | 100.00% | 100.00% | 100.00% | 0–0 |
| sparse_free | 100.00% | 100.00% | 100.00% | 100.00% | 3,556–3,667 |

## Which words depend on the selected coordinates?

A pass needs a recall drop of at least 50 percentage points, at most 5 points lost on other answers and at least 25 points more recall loss than under disjoint matched removal. The clean floor additionally requires 95% prompt accuracy, 90% complete scenes and 95% noun recall. The last three columns count nouns repeating in four or more seeds. Close also requires a control mismatch of at most 10% in those runs. Drops are percentage points averaged equally over nouns and seeds.

| Cell | Removed | Target drop | Control drop | Other drop | Control other | Raw | With floor | Also close |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_projected | 8 | +62.50 | +0.00 | +0.00 | +0.00 | 9 | 9 | 9 |
| dense_free | 8 | +0.00 | +0.00 | +0.00 | +0.00 | 0 | 0 | 0 |
| sparse_projected | 8 | +99.52 | +0.00 | +0.00 | +0.35 | 25 | 25 | 25 |
| sparse_free | 8 | +8.85 | +0.00 | +0.00 | +0.00 | 1 | 1 | 1 |
| dense_projected | 4 | +0.00 | +0.00 | +0.00 | +0.00 | 0 | 0 | 0 |
| dense_free | 4 | +0.00 | +0.00 | +0.00 | +0.00 | 0 | 0 | 0 |
| sparse_projected | 4 | +46.50 | +0.00 | +0.00 | +0.04 | 5 | 5 | 4 |
| sparse_free | 4 | +0.09 | +0.00 | +0.00 | +0.00 | 0 | 0 | 0 |

## How concentrated was the value vector?

The first two columns of percentages use the **same final validation-selected indices** at both times. The next two give each noun column’s own largest possible share of squared magnitude for that many coordinates at each time. These are column measurements. Retrieval also mixes other values.

| Cell | Removed | Selected at start | Selected at end | Best at start | Best at end | Control at end |
|---|---:|---:|---:|---:|---:|---:|
| dense_projected | 8 | 24.31% | 79.59% | 57.38% | 79.90% | 4.16% |
| dense_free | 8 | 26.08% | 43.61% | 57.38% | 45.19% | 12.13% |
| sparse_projected | 8 | 62.11% | 94.97% | 99.25% | 95.27% | 1.02% |
| sparse_free | 8 | 65.17% | 46.81% | 99.25% | 49.20% | 11.24% |
| dense_projected | 4 | 13.73% | 50.26% | 37.37% | 50.56% | 4.97% |
| dense_free | 4 | 17.50% | 26.90% | 37.37% | 27.65% | 7.18% |
| sparse_projected | 4 | 22.41% | 69.11% | 88.95% | 69.32% | 3.72% |
| sparse_free | 4 | 48.44% | 31.62% | 88.95% | 32.86% | 6.71% |

## Control quality and size of the edit

Controls match validation mean squares pooled across prompts. Mismatch divides total absolute differences by the average energy of the two sets. Energy lost uses target test prompts. Movement is the mean Euclidean change in the normalized read vector across all prompts. A close pooled match can still disturb a specific target much less.

| Cell | Removed | Median mismatch | Close / 125 | Energy lost | Control lost | Movement | Control movement |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense_projected | 8 | 1.46% | 125 | 77.91% | 4.46% | 0.407 | 0.406 |
| dense_free | 8 | 1.12% | 125 | 50.10% | 10.79% | 0.412 | 0.415 |
| sparse_projected | 8 | 2.24% | 124 | 91.49% | 1.65% | 0.386 | 0.388 |
| sparse_free | 8 | 1.59% | 124 | 58.05% | 8.64% | 0.407 | 0.411 |
| dense_projected | 4 | 1.02% | 124 | 48.78% | 5.04% | 0.262 | 0.266 |
| dense_free | 4 | 0.77% | 125 | 30.90% | 6.94% | 0.279 | 0.283 |
| sparse_projected | 4 | 1.56% | 124 | 65.62% | 3.97% | 0.245 | 0.252 |
| sparse_free | 4 | 1.36% | 125 | 39.35% | 5.88% | 0.271 | 0.278 |

## Paired seeds

Each cell gives the number of qualifying nouns out of 25, including the clean floor. Differences are projected minus free within each initialization.

| Seed | Removed | Dense projected | Dense free | Difference | Sparse projected | Sparse free | Difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| 401 | 8 | 11 | 0 | +11 | 25 | 4 | +21 |
| 419 | 8 | 14 | 0 | +14 | 25 | 2 | +23 |
| 431 | 8 | 18 | 0 | +18 | 24 | 4 | +20 |
| 443 | 8 | 17 | 0 | +17 | 25 | 0 | +25 |
| 457 | 8 | 18 | 0 | +18 | 25 | 1 | +24 |
| 401 | 4 | 0 | 0 | +0 | 15 | 0 | +15 |
| 419 | 4 | 0 | 0 | +0 | 11 | 0 | +11 |
| 431 | 4 | 0 | 0 | +0 | 11 | 0 | +11 |
| 443 | 4 | 0 | 0 | +0 | 13 | 0 | +13 |
| 457 | 4 | 0 | 0 | +0 | 10 | 0 | +10 |

## Interpretation limits

This design varies the starting distribution and the use of a projection. It builds in sentence boundaries, a name at the end of the question and separate address, content and readout matrices. A coordinate set can help transmit a token to its decoder without representing an independent concept. The selected sets can overlap across nouns. Distribution, hard clipping and orientation affect coordinate concentration. Five seeds share the same test scenes.

All 20 checkpoints were trained locally before evaluation. No older checkpoint was reused. Each prediction archive contains clean predictions, labels and edited predictions in the corresponding JSON noun-row order, with selected and control masks on its second axis.

[Plan](../../INIT_CONTROL.md) · [Implementation](../../init_control.py) · [All per-noun effects and hashes](results.json)
