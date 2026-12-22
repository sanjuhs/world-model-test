# What survived a change of scale or wording?

These comparisons follow the [main two-layer experiment](../MORNING_REPORT.md). They are exploratory. All rows include unsuccessful training runs.

## How many layers?

Each cell gives the percentage of complete pairs for seeds 17, 29 and 41 in order. All retrieval runs use 600 updates. The extra-loss row allocates 10% to the first exit. Width and depth change both parameter count and optimization. A one-layer failure here leaves open whether other one-layer designs could solve the task.

| Setting | Parameters | signed | A | B | C |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1 layer × 48](runs/width48_depth1/) | 23,260 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| [2 × 24](runs/width24_depth2/) | 11,672 | 91.0 / 100.0 / 99.3 | 0.1 / 0.0 / 80.8 | 0.0 / 0.0 / 0.0 | 97.0 / 99.1 / 99.7 |
| [2 × 48](runs/primary48/) | 41,720 | 99.8 / 92.4 / 100.0 | 0.1 / 0.0 / 0.0 | 0.5 / 0.0 / 96.6 | 99.9 / 100.0 / 100.0 |
| [2 × 96](runs/width96_depth2/) | 157,112 | 99.3 / 100.0 / 0.4 | 0.0 / 0.0 / 0.0 | 1.8 / 0.0 / 0.0 | 98.8 / 3.7 / 100.0 |
| [4 × 48](runs/width48_depth4/) | 78,640 | 4.0 / 37.9 / 0.9 | 0.1 / 0.2 / 0.2 | 1.2 / 0.5 / 1.0 | 0.3 / 0.5 / 100.0 |
| [2 × 48 with early loss](runs/width48_depth2aux/) | 41,720 | 100.0 / 99.9 / 99.9 | 0.1 / 0.1 / 89.6 | 0.0 / 0.2 / 0.3 | 99.8 / 100.0 / 99.9 |

All four one-layer models failed to solve both assignments together across all three seeds. At 11,672 parameters, C reached at least 97% on this measure across all three seeds. Two of three four-layer C runs fell below 1%. More layers alone did not reliably help.

## Two layouts, same distance

New training runs with 24,000 prompts and 1,000 updates. Both clauses were active or both were inventory entries. The mixed condition combines one of each. Score requires both names and both orders correct. Each entry is the median over the same five seeds, with extremes shown for transfer. There are 500 groups per split. Both layouts have fixed lengths.

| Model | Familiar layouts | Mixed layouts | Mixed min | Mixed max |
| --- | ---: | ---: | ---: | ---: |
| signed | 5.00% | 5.80% | 3.80% | 99.60% |
| A | 4.00% | 4.00% | 1.20% | 6.00% |
| B | 1.60% | 1.20% | 0.40% | 2.40% |
| C | 100.00% | 100.00% | 100.00% | 100.00% |

[Data generator](../curriculum/flex.py) · [Per-seed results](runs/flex48/)

## A fresh split and varied lengths

A second experiment changes the split seed, question lengths and all training seeds. It compares untied and tied factors in a new setting. Tied B keeps C’s nonnegative factors and replaces subtraction and ReLU with division. Tied signed uses signed factors with ReLU. Differences between these two controls can come from initialization and nonlinearities as well as sign. Every model has 41,720 parameters. All scores below require all four answers. The last two columns use lengths never seen in training.

| Arm | ≥90% mixed | Familiar | Mixed 14 | Mixed 13 | Mixed 12 | Mixed 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | 1/5 | 7.80% | 7.20% | 5.40% | 5.00% | 2.20% |
| B | 0/5 | 1.20% | 1.20% | 1.00% | 0.00% | 0.00% |
| C | 4/5 | 100.00% | 100.00% | 100.00% | 19.40% | 1.40% |
| tied_B | 2/5 | 99.40% | 4.60% | 4.40% | 0.00% | 0.00% |
| tied_signed | 5/5 | 100.00% | 100.00% | 100.00% | 14.40% | 0.20% |

Columns after the run count are medians across seeds. A high familiar-layout score can coexist with poor mixed-layout performance. Signed tied factors also solve the mixed task reliably, so the original C result cannot be attributed to the sign constraint alone.

[Design](TYING.md) · [Every seed](runs/tying/)

[Tied factors on the original prompts](runs/tied_primary/README.md)

[A curriculum for B](runs/b_curriculum/README.md)
