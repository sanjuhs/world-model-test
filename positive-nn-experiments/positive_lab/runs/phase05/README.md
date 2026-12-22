# Phase 0.5 · What can advance?

**Semi is eligible for a matched v2 data pilot.** Semi led on v1 prose in all three pairs.

The three decisions are independent. Width scaling and 50M training remain on hold. All language models used 10,001,748 v1 targets, 8,102 updates, width 64, eight layers, four heads and 128 tokens of context. The v2 numbers measure transfer before any v2 training. All scores use validation data. No test split was evaluated.

[Review brief](GEMINI_REVIEW.md) · [Interactive comparison](index.html) · [Fixed protocol](../../PHASE05.md) · [Computed results](results.json) · [Per-model measurements](scores/) · [Reproduction](REPRODUCE.md)

## A · Semi-nonnegative language model versus Transformer

Both models have 922,688 parameters. Semi uses ReLU and nonnegative MLP output weights with a signed attention and residual path. The Transformer uses GELU. The runs share the same token order across seeds. Seed 101 informed the revised attention rule. Seeds 202 and 303 are new checks. PPL is perplexity. Lower is better.

| Model and seed | v1 PPL | Prose | v2 PPL | v2 prose | Gate misses |
|---|---:|---:|---:|---:|---:|
| Semi 101 | 45.177 | 15.735 | 64.705 | 20.379 | Pass |
| Transformer 101 | 48.656 | 16.800 | 64.476 | 21.691 | Pass |
| Semi 202 | 45.121 | 15.619 | 63.533 | 20.222 | Pass |
| Transformer 202 | 45.223 | 16.900 | 68.889 | 21.992 | Pass |
| Semi 303 | 44.782 | 15.645 | 63.024 | 20.296 | Pass |
| Transformer 303 | 52.101 | 17.027 | 72.352 | 22.250 | Pass |

Differences below are Semi minus Transformer in nats per token. Negative favors Semi. Mean perplexities are exp(mean loss), and relative changes are exp(mean difference) − 1.

| Pair | v1 prose | v1 overall | v2 prose | v2 overall |
|---|---:|---:|---:|---:|
| 101 | -0.06554 | -0.07417 | -0.06244 | +0.00355 |
| 202 | -0.07883 | -0.00226 | -0.08388 | -0.08094 |
| 303 | -0.08467 | -0.15138 | -0.09191 | -0.13802 |
| Mean ΔCE | -0.07635 | -0.07593 | -0.07941 | -0.07180 |
| PPL change | -7.35% | -7.31% | -7.63% | -6.93% |
| Semi PPL | 15.666 | 45.026 | 20.299 | 63.750 |
| Transformer PPL | 16.909 | 48.579 | 21.977 | 68.496 |

### Where does the v2 result come from?

Perplexity by source. Stories, dialogue and creative writing contribute to the prose figure. All other sources contribute to v2 exercises. The score includes prompts.

| Model | Stories | Dialogue | Creative | Social | Comprehension | Grounded | Math |
|---|---:|---:|---:|---:|---:|---:|---:|
| Semi 101 | 21.81 | 18.16 | 24.65 | 253.36 | 190.71 | 522.42 | 2154.56 |
| Transformer 101 | 23.13 | 19.55 | 25.46 | 272.05 | 210.93 | 441.36 | 1250.81 |
| Semi 202 | 21.59 | 18.12 | 24.16 | 250.15 | 204.20 | 427.46 | 2120.66 |
| Transformer 202 | 23.49 | 19.72 | 26.15 | 257.96 | 209.27 | 433.98 | 2735.13 |
| Semi 303 | 21.79 | 18.05 | 24.48 | 224.91 | 177.05 | 453.18 | 2383.65 |
| Transformer 303 | 23.70 | 19.96 | 26.72 | 260.70 | 211.36 | 573.55 | 3308.32 |

### Sparsity and intervention

Effective units measure how many units contribute substantially per token and layer. Selectivity measures how much larger their contributions are on nouns in the target category. The adjusted effect measures extra loss from removing four selected final-layer units on target versus other nouns, after subtracting a matched removal control. Positive is more specific. The two architectural changes prevent attribution to either one alone.

| Three-seed mean | Effective units of 256 | Selectivity | Adjusted effect (nats) | Energy mismatch |
|---|---:|---:|---:|---:|
| Semi | 12.88 | +0.1998 | -0.0084 | 7.3% |
| Transformer | 47.64 | +0.0977 | +0.0042 | 4.4% |

[Layer firing rates, unit selection, held-out nouns and controls](features/README.md)

## B · Readout and label smoothing

Seed 101 only. Within each architecture, rows are ranked by v1 overall loss. Log denotes a trainable nonnegative bias initialized to log(1 + count). Zero denotes a bias frozen at zero. Percentages are training label smoothing. Validation uses ordinary cross-entropy with no smoothing or temperature fitting. v1 has 256,834 tokens, including 102,573 prose and 154,261 exercise tokens. Rare means fewer than 500 training occurrences and covers 9,853 exercise targets. v2 has 218,669 tokens with 137,073 in prose.

| Configuration | v1 PPL | Prose | Exercises | Rare CE | v2 PPL | v2 prose | Gate misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Asymmetric zero 3% | 68.13 | 32.71 | 110.97 | 10.406 | 114.87 | 43.72 | language, context, passage |
| Asymmetric log 3% | 70.26 | 32.35 | 117.68 | 10.690 | 110.63 | 43.54 | language, context |
| Asymmetric zero 0% | 112.60 | 36.99 | 236.02 | 16.297 | 163.61 | 49.08 | language, context |
| Asymmetric log 0% | 147.49 | 37.20 | 368.59 | 18.705 | 176.76 | 49.77 | language, context, passage |
| CP zero 3% | 72.01 | 38.34 | 109.52 | 10.852 | 123.77 | 51.03 | language, attention, context |
| CP log 3% | 77.12 | 37.99 | 123.50 | 10.489 | 119.84 | 50.90 | language, context, passage |
| CP zero 0% | 111.93 | 43.01 | 211.44 | 16.039 | 167.82 | 57.03 | language, attention, context |
| CP log 0% | 144.91 | 42.59 | 327.14 | 18.406 | 182.92 | 56.80 | language, attention, context, passage |

| Configuration | Bias min / max | Top-1 v1 | Rare top-1 | ΔCE v1 | ΔCE v2 | Regressions vs log 0% |
|---|---:|---:|---:|---:|---:|---:|
| Asymmetric zero 3% | 0.000 / 0.000 | 39.48% | 2.21% | -0.7724 | -0.4310 | state_rank, gain8, prose_gain8 |
| Asymmetric log 3% | 1.342 / 11.293 | 39.58% | 2.44% | -0.7415 | -0.4686 | state_rank |
| Asymmetric zero 0% | 0.000 / 0.000 | 39.00% | 2.04% | -0.2700 | -0.0773 | state_rank |
| Asymmetric log 0% | 0.000 / 11.186 | 39.01% | 2.52% | +0.0000 | +0.0000 | — |
| CP zero 3% | 0.000 / 0.000 | 37.05% | 1.89% | -0.6993 | -0.3906 | state_rank, gain8, prose_gain8 |
| CP log 3% | 0.974 / 11.539 | 37.38% | 1.65% | -0.6307 | -0.4228 | state_rank |
| CP zero 0% | 0.000 / 0.000 | 36.39% | 1.49% | -0.2582 | -0.0861 | prose, v2_prose, gain8, prose_gain8 |
| CP log 0% | 0.000 / 11.464 | 36.81% | 1.85% | +0.0000 | +0.0000 | — |

Freezing averages zero minus log over both smoothing levels. Smoothing averages 3% minus 0% over both biases. Interaction is the smoothing effect with frozen zero minus that with log. Negative main effects reduce loss. These interventions also change the learned representations. The frozen comparison bundles initialization and trainability. A win needs replication.

| Effect in nats | v1 | Prose | Exercises | Rare | Frequent | v2 | v2 prose | v2 exercises |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Asymmetric freeze | -0.1504 | +0.0027 | -0.2522 | -1.3461 | -0.1776 | -0.0198 | -0.0049 | -0.0450 |
| Asymmetric smooth | -0.6220 | -0.1315 | -0.9482 | -6.9531 | -0.5385 | -0.4111 | -0.1248 | -0.8922 |
| Asymmetric interaction | +0.2391 | +0.0165 | +0.3871 | +2.1241 | +0.2686 | +0.1150 | +0.0180 | +0.2779 |
| CP freeze | -0.1634 | +0.0095 | -0.2783 | -1.0025 | -0.2289 | -0.0269 | +0.0034 | -0.0778 |
| CP smooth | -0.5359 | -0.1146 | -0.8160 | -6.5520 | -0.4246 | -0.3637 | -0.1104 | -0.7890 |
| CP interaction | +0.1897 | -0.0006 | +0.3162 | +2.7302 | +0.1515 | +0.1184 | -0.0013 | +0.3195 |

[Readout training and verification](readout/README.md)

## Which language checks failed?

Language requires <55 overall and <30 prose PPL, also beating the bigram (69.73 and 42.36). Deep attention needs median VO rank >5 in layers 2–8 and replacement losses above +0.25 and +0.15 nats. Minimum rank is diagnostic under the revised rule. The original Phase 0 result stands. State and context need layer 8 rank >10, eight-token gain ≥0.020 overall and >0 in prose. The matched suffix probe has 45,429 positions, including 2,236 prose positions.

| Model | Median VO | Min VO | ΔCE 2–8 | ΔCE 3–8 | L8 rank | Top energy | Gain 8 | Prose gain 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Semi 101 | 16.06 | 3.58 | +1.5452 | +1.2199 | 29.22 | 18.5% | +0.19898 | +0.01489 |
| Transformer 101 | 14.27 | 11.70 | +1.0429 | +0.7091 | 32.51 | 14.7% | +0.17356 | +0.01493 |
| Semi 202 | 15.64 | 5.13 | +1.5196 | +0.9936 | 27.55 | 18.5% | +0.20324 | +0.01133 |
| Transformer 202 | 14.19 | 12.83 | +0.8377 | +0.6461 | 33.21 | 14.6% | +0.18640 | +0.01421 |
| Semi 303 | 16.67 | 2.67 | +1.3946 | +0.9663 | 26.99 | 20.6% | +0.18755 | +0.01259 |
| Transformer 303 | 13.79 | 12.34 | +0.9332 | +0.6609 | 33.12 | 14.4% | +0.17916 | +0.00954 |
| Asymmetric zero 3% | 5.93 | 3.51 | +0.5905 | +0.3437 | 7.68 | 60.4% | +0.02544 | +0.00131 |
| Asymmetric log 3% | 6.84 | 4.15 | +0.7167 | +0.3678 | 5.92 | 66.8% | +0.03260 | +0.00249 |
| Asymmetric zero 0% | 6.64 | 1.99 | +0.5803 | +0.2972 | 7.94 | 59.4% | +0.03207 | +0.00315 |
| Asymmetric log 0% | 5.71 | 4.48 | +0.7471 | +0.3860 | 8.26 | 58.7% | +0.03003 | +0.00188 |
| CP zero 3% | 3.52 | 1.76 | +0.3221 | +0.2367 | 5.93 | 66.0% | +0.02524 | -0.00036 |
| CP log 3% | 5.50 | 3.52 | +0.5243 | +0.4769 | 5.01 | 70.1% | +0.03313 | +0.00218 |
| CP zero 0% | 4.29 | 1.92 | +0.3797 | +0.2759 | 6.57 | 63.7% | +0.02558 | +0.00088 |
| CP log 0% | 4.61 | 2.68 | +0.5518 | +0.4970 | 6.22 | 65.0% | +0.03134 | +0.00162 |

### Can the model follow a changed passage?

v1 compares intact and shuffled passages of matched length on 2,909 questions. A pass requires positive gains in both exact accuracy and log probability of the whole answer. The harder swap check counts pairs with both different answers generated correctly. v2 choice selects among family answers using likelihood. Exact requires greedy generation through the end token. A whole family requires every member correct. A fixed answer per family reaches at most 48.11% choice on individual questions and zero complete families.

| Model | Intact | Shuffled | Gain (pp) | Δ log p | Swaps /139 | v2 choice /636 | Families /306 | v2 exact /636 | Exact families /306 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Semi 101 | 213 | 148 | +2.23 | +1.621 | 1 | 308 | 3 | 13 | 0 |
| Transformer 101 | 160 | 107 | +1.82 | +1.281 | 2 | 299 | 3 | 6 | 0 |
| Semi 202 | 234 | 136 | +3.37 | +1.679 | 3 | 301 | 1 | 7 | 0 |
| Transformer 202 | 193 | 127 | +2.27 | +1.540 | 3 | 304 | 5 | 11 | 0 |
| Semi 303 | 243 | 165 | +2.68 | +1.521 | 2 | 303 | 5 | 10 | 0 |
| Transformer 303 | 219 | 144 | +2.58 | +1.351 | 6 | 307 | 5 | 9 | 0 |
| Asymmetric zero 3% | 90 | 90 | +0.00 | +0.147 | 2 | 306 | 0 | 11 | 0 |
| Asymmetric log 3% | 123 | 106 | +0.58 | +0.163 | 0 | 306 | 0 | 13 | 0 |
| Asymmetric zero 0% | 105 | 86 | +0.65 | +0.162 | 2 | 307 | 1 | 8 | 0 |
| Asymmetric log 0% | 113 | 113 | +0.00 | +0.115 | 0 | 306 | 2 | 8 | 0 |
| CP zero 3% | 160 | 159 | +0.03 | +0.092 | 0 | 301 | 0 | 9 | 0 |
| CP log 3% | 82 | 88 | -0.21 | +0.103 | 0 | 307 | 1 | 6 | 0 |
| CP zero 0% | 140 | 134 | +0.21 | +0.070 | 0 | 305 | 1 | 10 | 0 |
| CP log 0% | 120 | 112 | +0.28 | -0.077 | 0 | 308 | 2 | 7 | 0 |

### Supplementary check on answers versus prompts

The v1 exercise loss includes 138,304 prompt tokens and 15,957 answer tokens across 3,088 questions and 158 writing tasks. Prompts end at the A marker. Each answer includes its final punctuation and end token. The text column excludes the end token. v2 covers 41,884 prompt and 2,803 answer tokens on the same 636 social and comprehension questions as above. The v2 exercise column in the readout comparison also includes math and grounded text. These diagnostic splits do not affect the gates.

| Model | v1 prompt CE | Answer CE | Text CE | Text top-1 | v2 prompt CE | Answer CE | Text CE | Text top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Semi 101 | 4.690 | 2.973 | 3.725 | 45.79% | 5.497 | 4.049 | 5.235 | 33.13% |
| Transformer 101 | 4.761 | 3.130 | 3.918 | 42.49% | 5.571 | 4.298 | 5.523 | 25.43% |
| Semi 202 | 4.696 | 2.947 | 3.685 | 46.74% | 5.527 | 3.982 | 5.136 | 31.24% |
| Transformer 202 | 4.636 | 2.995 | 3.758 | 44.83% | 5.540 | 4.235 | 5.476 | 29.44% |
| Semi 303 | 4.673 | 3.007 | 3.771 | 46.50% | 5.387 | 4.127 | 5.338 | 33.36% |
| Transformer 303 | 4.878 | 3.128 | 3.923 | 43.12% | 5.556 | 4.163 | 5.376 | 25.66% |
| Asymmetric zero 3% | 4.870 | 3.315 | 4.150 | 39.23% | 5.836 | 4.118 | 5.316 | 31.10% |
| Asymmetric log 3% | 4.926 | 3.398 | 4.256 | 39.35% | 5.784 | 4.138 | 5.341 | 29.63% |
| Asymmetric zero 0% | 5.683 | 3.562 | 4.468 | 38.67% | 6.558 | 4.492 | 5.806 | 29.35% |
| Asymmetric log 0% | 6.155 | 3.780 | 4.743 | 39.86% | 6.648 | 4.638 | 5.996 | 27.78% |
| CP zero 3% | 4.871 | 3.182 | 3.980 | 38.59% | 5.873 | 4.077 | 5.261 | 32.40% |
| CP log 3% | 4.984 | 3.365 | 4.205 | 38.73% | 5.843 | 4.151 | 5.344 | 31.10% |
| CP zero 0% | 5.571 | 3.476 | 4.354 | 37.80% | 6.415 | 4.214 | 5.446 | 32.49% |
| CP log 0% | 6.014 | 3.856 | 4.834 | 37.59% | 6.522 | 4.661 | 6.024 | 30.64% |

## C · Supervised retrieval

These are separate models trained from scratch on 99,900 examples twice. Each scene requires all six answers for three owners in two clause orders. Only the final 3,122-step result counts. A pass requires 361 scenes out of 450. The Both column counts prompts correct before and after cycling the names in the facts. Four-owner scenes are an extrapolation check.

| Model | Parameters | Half /450 | Final /450 | Prompts /2700 | Middle /900 | Both /2700 | Four /450 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Asymmetric | 271,038 | 168 | 275 | 2410 | 769 | 2212 | 131 | Fail |
| Q/K only | 238,270 | 395 | 437 | 2687 | 889 | 2671 | 372 | Pass |
| V/O only | 238,270 | 0 | 154 | 2096 | 644 | 1673 | 23 | Fail |
| CP | 205,502 | 287 | 416 | 2665 | 882 | 2634 | 338 | Pass |
| Hybrid 0,3 | 254,654 | 0 | 13 | 1615 | 461 | 1037 | 0 | Fail |
| Hybrid 1,2 | 254,654 | 0 | 189 | 2212 | 682 | 1912 | 45 | Fail |
| Transformer | 402,173 | 0 | 0 | 906 | 300 | 17 | 0 | Fail |
| Semi | 402,173 | 0 | 0 | 902 | 319 | 5 | 0 | Fail |

All strict arms use density 0.05 with a shared bank of initial tensors. The hybrids tie Q/K only on the indicated heads. CP ties both paths. Asymmetric ties neither. Unshared factors start independently, so tying also changes initial similarity and model size. One seed and a separate 61-word task cannot establish language-model comprehension.

[Binding methods, factorial effects and diagnostics](binding/README.md) · [Previous Phase 0 decision](../phase0/README.md)
