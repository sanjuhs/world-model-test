# Which MLP units affect noun prediction?

Frozen width-64 language models. The screen covers 256,834 v1 validation positions and 3,999 next-token occurrences of the [64 predefined nouns](../../../NOUN_PROBE.md). No training or test scoring occurred in this probe. These measurements do not change the scaling decision.

**semi_nonnegative** averaged 12.9 effective units per layer and an adjusted effect of -0.0084 nats per noun. 0/8 categories had a positive adjusted effect in all three seeds.

**true_transformer** averaged 47.6 effective units per layer and an adjusted effect of +0.0042 nats per noun. 2/8 categories had a positive adjusted effect in all three seeds (Vehicles, Furnishings).

## Contribution concentration

For each token and layer, a unit contributes its activation times one output-weight row. For contribution lengths a, the effective count is (Σa)² / Σa², or zero when the update is silent. Equal contributions from k units give k. Each layer has 256 units. Lower counts indicate greater concentration. This measure includes negative GELU responses by magnitude. A positive-activation rate alone cannot compare ReLU and GELU sparsity.

| Model | Seed | Effective count | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| semi_nonnegative | 101 | 12.7 | 63.7 | 2.4 | 3.2 | 3.8 | 4.5 | 5.1 | 5.4 | 13.6 |
| true_transformer | 101 | 22.7 | 70.9 | 25.4 | 12.2 | 6.9 | 3.0 | 11.1 | 11.0 | 40.8 |
| semi_nonnegative | 202 | 13.3 | 61.7 | 3.6 | 3.9 | 4.1 | 4.1 | 5.2 | 7.1 | 16.8 |
| true_transformer | 202 | 64.2 | 69.9 | 21.3 | 137.7 | 89.4 | 130.7 | 10.5 | 12.8 | 40.9 |
| semi_nonnegative | 303 | 12.6 | 60.3 | 3.4 | 3.0 | 4.1 | 3.8 | 4.8 | 6.6 | 14.9 |
| true_transformer | 303 | 56.1 | 70.9 | 32.2 | 19.6 | 134.6 | 134.1 | 11.1 | 10.0 | 36.5 |

### Semi-nonnegative ReLU activity

Each entry is the fraction of all token and unit combinations with h > 0. The JSON also records exact-zero and positive fractions for both architectures.

| Seed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 40.67% | 1.42% | 1.94% | 2.34% | 2.85% | 3.24% | 3.58% | 10.32% |
| 202 | 39.72% | 2.17% | 2.38% | 2.58% | 2.56% | 3.33% | 4.78% | 11.68% |
| 303 | 38.71% | 2.09% | 1.83% | 2.44% | 2.34% | 2.96% | 4.41% | 10.67% |

## Can four final-layer units influence a category selectively?

For each category, use alternating columns of the noun table to select units. Sample 32 training prefixes per selection noun without replacement. Rank units by the target-minus-other difference in mean contribution length divided by its pooled standard deviation. Remove the top four. Separately remove four disjoint controls matched one-to-one on pooled mean squared contribution length. Match error is the sum of absolute differences divided by the average total of the two sets.

Score every validation prefix for nouns in the other columns, then reverse the halves. Selection and measurement use different nouns, all familiar to the trained LM. Average occurrences within nouns, then nouns, categories and folds equally. Selectivity is the target-minus-other mean contribution length divided by their sum, averaged over units. A zero denominator contributes zero.

| Model | Seed | Selectivity | Control | Match error | Target ΔCE | Other ΔCE | Control gap | Adjusted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| semi_nonnegative | 101 | +0.157 | -0.167 | 10.39% | -0.0182 | -0.0071 | +0.0104 | -0.0215 |
| true_transformer | 101 | +0.093 | -0.028 | 5.37% | +0.0064 | -0.0045 | -0.0076 | +0.0185 |
| semi_nonnegative | 202 | +0.302 | -0.298 | 8.57% | -0.0166 | -0.0137 | +0.0050 | -0.0079 |
| true_transformer | 202 | +0.111 | -0.010 | 4.27% | -0.0181 | -0.0071 | +0.0039 | -0.0149 |
| semi_nonnegative | 303 | +0.141 | -0.436 | 2.91% | -0.0136 | -0.0291 | +0.0112 | +0.0043 |
| true_transformer | 303 | +0.089 | -0.006 | 3.43% | +0.0028 | -0.0047 | -0.0016 | +0.0091 |

ΔCE is the increase in full-vocabulary loss in nats when units are zeroed at the position predicting the noun. Positive values indicate worse prediction. The gap subtracts the effect on the seven other categories from the target effect. Adjusted subtracts the matched-control gap from the selected-unit gap.

### Adjusted effect by category

| Model | Seed | Food | Music | Vehicles | Worn | School | Play | Tableware | Furnishings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| semi_nonnegative | 101 | -0.0693 | -0.0322 | -0.0219 | -0.0053 | -0.0074 | -0.0071 | -0.0223 | -0.0063 |
| true_transformer | 101 | +0.0522 | +0.0143 | +0.0803 | -0.0098 | +0.0072 | +0.0109 | -0.0194 | +0.0124 |
| semi_nonnegative | 202 | +0.0088 | -0.0047 | -0.0386 | +0.0365 | -0.0011 | -0.0014 | -0.0233 | -0.0394 |
| true_transformer | 202 | -0.0415 | -0.0019 | +0.0030 | -0.0028 | -0.0222 | +0.0037 | -0.0809 | +0.0236 |
| semi_nonnegative | 303 | -0.0086 | -0.0086 | +0.0203 | -0.0176 | +0.0025 | -0.0216 | +0.0758 | -0.0077 |
| true_transformer | 303 | -0.0086 | +0.0260 | +0.0091 | -0.0026 | +0.0394 | -0.0097 | -0.0098 | +0.0288 |

Masks may overlap across categories. Matching pooled unit energy leaves per-example differences in update length and direction. Repeated phrases, word frequency and prompt templates may drive effects. The two architectures differ in both activation and output-weight constraint. These comparisons cannot isolate either change or demonstrate general concept representations. Three seeds share the same examples.

[Raw scores, masks and hashes](results.json) · [Implementation](../../../phase05_features.py)
