# Which MLP features support word prediction in stories?

9 of nine wave-one checkpoints scored. The new assay covers 3,909 word and document pairs in 735 of 740 validation prose documents. 61 of 64 words occur in at least five validation documents. No validation coverage was used to select words.

A positive CE change means removing the units increased exact next-token loss in nats. A positive mass change means removal reduced probability on the eight tokens in the word’s category, in percentage points. Raw measures full removal. Adjusted compares the selected units against controls after matching training perturbation energy. Specificity subtracts the effect on other categories from the adjusted effect on the target category.

## Mean results across three seeds, layers 2 through 7

| Model | Raw CE | Adjusted CE | Positive seeds | Raw mass | Adjusted mass | Positive seeds |
|---|---:|---:|---:|---:|---:|---:|
| semi_nonnegative | +0.09103 | +0.05929 | 3/3 | +1.4241 | +0.9597 | 3/3 |
| relu_signed | +0.06151 | +0.04841 | 3/3 | +1.1403 | +0.9161 | 3/3 |
| true_transformer | +0.01513 | +0.01206 | 3/3 | +0.1954 | +0.1752 | 3/3 |

Positive seed counts use the adjusted outcomes. Each seed sees the same evaluation documents. These are descriptive results on validation data.

## Individual checkpoints, layers 2 through 7

| Model | Seed | Raw CE | Adjusted CE | Raw mass | Adjusted mass | CE specificity | Mass specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| [semi_nonnegative](semi_nonnegative_101.json) | 101 | +0.09039 | +0.06443 | +1.4540 | +1.0793 | +0.07093 | +1.0499 |
| [semi_nonnegative](semi_nonnegative_202.json) | 202 | +0.08770 | +0.05212 | +1.3088 | +0.7955 | +0.06105 | +0.7459 |
| [semi_nonnegative](semi_nonnegative_303.json) | 303 | +0.09500 | +0.06132 | +1.5094 | +1.0042 | +0.07080 | +0.9689 |
| [relu_signed](relu_signed_101.json) | 101 | +0.05901 | +0.04824 | +1.3653 | +1.1585 | +0.05332 | +1.1103 |
| [relu_signed](relu_signed_202.json) | 202 | +0.07492 | +0.05771 | +1.2254 | +0.9441 | +0.06066 | +0.9051 |
| [relu_signed](relu_signed_303.json) | 303 | +0.05059 | +0.03928 | +0.8301 | +0.6458 | +0.04358 | +0.6196 |
| [true_transformer](true_transformer_101.json) | 101 | +0.02014 | +0.01601 | +0.2511 | +0.2064 | +0.01724 | +0.1927 |
| [true_transformer](true_transformer_202.json) | 202 | +0.00619 | +0.00583 | +0.1181 | +0.1125 | +0.00599 | +0.1093 |
| [true_transformer](true_transformer_303.json) | 303 | +0.01908 | +0.01436 | +0.2170 | +0.2067 | +0.01549 | +0.1918 |

## Final layer on the same v2 prose

| Model | Seed | Raw CE | Adjusted CE | Raw mass | Adjusted mass | CE specificity | Mass specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| [semi_nonnegative](semi_nonnegative_101.json) | 101 | +0.09211 | +0.07090 | +1.3137 | +0.8835 | +0.07979 | +0.8576 |
| [semi_nonnegative](semi_nonnegative_202.json) | 202 | +0.07384 | +0.07964 | +0.2857 | +0.4183 | +0.08773 | +0.4367 |
| [semi_nonnegative](semi_nonnegative_303.json) | 303 | +0.14112 | +0.11104 | +0.3358 | +0.1611 | +0.12679 | +0.1488 |
| [relu_signed](relu_signed_101.json) | 101 | +0.15048 | +0.12703 | +0.7664 | +0.7142 | +0.13852 | +0.6725 |
| [relu_signed](relu_signed_202.json) | 202 | +0.13045 | +0.10655 | +0.6233 | +0.7402 | +0.11698 | +0.6724 |
| [relu_signed](relu_signed_303.json) | 303 | +0.24673 | +0.18446 | +3.1733 | +2.9834 | +0.19639 | +2.8425 |
| [true_transformer](true_transformer_101.json) | 101 | +0.09542 | +0.06427 | +0.5190 | +0.2712 | +0.06939 | +0.2802 |
| [true_transformer](true_transformer_202.json) | 202 | +0.15263 | +0.12197 | +0.1331 | +0.0704 | +0.13273 | +0.0416 |
| [true_transformer](true_transformer_303.json) | 303 | +0.08952 | +0.07892 | +0.5160 | +0.4513 | +0.08303 | +0.4336 |

## Layer detail

Averages over available seeds. Effective count measures how many equally large units would have the observed contribution concentration. The lens columns count how many of the eight category tokens appear among the top 20 static vocabulary projections. These rankings omit context and downstream computation.

| Model | Layer | Effective count | Selectivity | Raw CE | Adjusted CE | Raw mass | Adjusted mass | Lens | Control lens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| semi_nonnegative | 2 | 3.1 | +0.557 | -0.00401 | -0.00757 | +0.1349 | -0.0229 | 0.15 | 0.00 |
| semi_nonnegative | 3 | 4.4 | +0.675 | +0.07721 | +0.04927 | +1.3357 | +0.8681 | 0.46 | 0.02 |
| semi_nonnegative | 4 | 3.9 | +0.673 | +0.06530 | +0.03330 | +1.5602 | +0.9771 | 0.31 | 0.04 |
| semi_nonnegative | 5 | 3.9 | +0.693 | +0.12886 | +0.08977 | +2.0275 | +1.3577 | 0.17 | 0.00 |
| semi_nonnegative | 6 | 3.9 | +0.711 | +0.10366 | +0.07618 | +1.7809 | +1.4107 | 0.19 | 0.06 |
| semi_nonnegative | 7 | 4.9 | +0.687 | +0.17517 | +0.11479 | +1.7052 | +1.1673 | 0.67 | 0.06 |
| semi_nonnegative | 8 | 8.4 | +0.621 | +0.10236 | +0.08719 | +0.6451 | +0.4876 | 0.12 | 0.02 |
| relu_signed | 2 | 7.1 | +0.672 | +0.02418 | +0.01781 | +0.3694 | +0.2570 | 0.35 | 0.06 |
| relu_signed | 3 | 5.0 | +0.581 | +0.01521 | +0.01029 | +0.3203 | +0.2473 | 0.44 | 0.12 |
| relu_signed | 4 | 8.2 | +0.681 | +0.02519 | +0.01798 | +0.8507 | +0.6735 | 0.48 | 0.04 |
| relu_signed | 5 | 9.8 | +0.658 | +0.06721 | +0.05024 | +1.5515 | +1.1887 | 0.85 | 0.08 |
| relu_signed | 6 | 9.0 | +0.634 | +0.04943 | +0.04409 | +1.0439 | +0.9433 | 0.71 | 0.06 |
| relu_signed | 7 | 13.0 | +0.699 | +0.18783 | +0.15002 | +2.7057 | +2.1870 | 1.50 | 0.15 |
| relu_signed | 8 | 25.8 | +0.695 | +0.17589 | +0.13935 | +1.5210 | +1.4793 | 0.83 | 0.02 |
| true_transformer | 2 | 32.9 | +0.506 | +0.06925 | +0.05751 | +1.1028 | +1.0469 | 0.60 | 0.02 |
| true_transformer | 3 | 51.7 | +0.281 | +0.00001 | +0.00004 | +0.0001 | +0.0001 | 0.04 | 0.08 |
| true_transformer | 4 | 48.7 | +0.216 | +0.00023 | -0.00012 | +0.0018 | -0.0075 | 0.02 | 0.02 |
| true_transformer | 5 | 51.2 | +0.276 | +0.00340 | +0.00122 | +0.0491 | +0.0039 | 0.12 | 0.00 |
| true_transformer | 6 | 39.8 | +0.276 | +0.00439 | +0.00321 | +0.0191 | +0.0091 | 0.04 | 0.02 |
| true_transformer | 7 | 5.9 | +0.285 | +0.01351 | +0.01053 | -0.0005 | -0.0011 | 0.15 | 0.12 |
| true_transformer | 8 | 24.2 | +0.456 | +0.11252 | +0.08839 | +0.3894 | +0.2643 | 0.10 | 0.02 |

## Categories in layers 2 through 7

Mean effects over available seeds and both folds. A positive count uses the adjusted category mass effect in each seed. Shared words, documents and masks make these comparisons dependent.

| Model | Category | Raw CE | Adjusted CE | Raw mass | Adjusted mass | Positive seeds |
|---|---|---:|---:|---:|---:|---:|
| semi_nonnegative | Animals | +0.09268 | +0.06849 | +1.2170 | +0.9093 | 3/3 |
| relu_signed | Animals | +0.06497 | +0.05673 | +1.6613 | +1.2849 | 3/3 |
| true_transformer | Animals | +0.02866 | +0.01958 | +0.3661 | +0.3184 | 2/3 |
| semi_nonnegative | Food | +0.07826 | +0.06194 | +0.3108 | +0.2570 | 3/3 |
| relu_signed | Food | +0.03763 | +0.03238 | +0.2419 | +0.2117 | 3/3 |
| true_transformer | Food | +0.00956 | +0.00767 | +0.0547 | +0.0595 | 2/3 |
| semi_nonnegative | People | +0.03062 | +0.01690 | +1.2541 | +0.7883 | 3/3 |
| relu_signed | People | +0.01447 | +0.01351 | +0.4997 | +0.4078 | 3/3 |
| true_transformer | People | +0.00862 | +0.00701 | +0.2024 | +0.1598 | 3/3 |
| semi_nonnegative | Places | +0.08585 | +0.05587 | +2.6283 | +1.8556 | 3/3 |
| relu_signed | Places | +0.06624 | +0.05155 | +2.0207 | +1.5286 | 3/3 |
| true_transformer | Places | +0.01402 | +0.01346 | +0.5135 | +0.5035 | 3/3 |
| semi_nonnegative | Body | +0.11475 | +0.08564 | +1.3421 | +1.0183 | 3/3 |
| relu_signed | Body | +0.11317 | +0.09080 | +1.2841 | +1.0634 | 3/3 |
| true_transformer | Body | +0.02163 | +0.02024 | +0.2277 | +0.2047 | 3/3 |
| semi_nonnegative | Colors | +0.04924 | +0.03057 | +0.2066 | +0.1499 | 1/3 |
| relu_signed | Colors | +0.02602 | +0.01124 | +0.1925 | +0.1139 | 2/3 |
| true_transformer | Colors | +0.00222 | +0.00211 | +0.0127 | +0.0130 | 2/3 |
| semi_nonnegative | Feelings | +0.17319 | +0.10247 | +3.8601 | +2.4586 | 3/3 |
| relu_signed | Feelings | +0.08751 | +0.07565 | +2.7521 | +2.3863 | 3/3 |
| true_transformer | Feelings | +0.01501 | +0.01279 | +0.2088 | +0.2005 | 2/3 |
| semi_nonnegative | Motion | +0.10365 | +0.05243 | +0.5737 | +0.2404 | 2/3 |
| relu_signed | Motion | +0.08205 | +0.05539 | +0.4697 | +0.3324 | 3/3 |
| true_transformer | Motion | +0.02134 | +0.01365 | -0.0226 | -0.0577 | 1/3 |

## Control checks

Scale is the retained fraction of the larger intervention after matching on training prefixes. The training energy difference is zero after matching. Validation energy differences can remain. Imbalance divides the absolute energy difference by the average of the two energies. The last column reports the maximum absolute logit difference in a replay check against full recomputation.

| Model | Seed | L2–7 mean scale | Train before | Validation before | Validation after | Maximum replay error |
|---|---:|---:|---:|---:|---:|---:|
| semi_nonnegative | 101 | 0.844 | 34.3% | 47.2% | 39.6% | 1.1e-05 |
| semi_nonnegative | 202 | 0.828 | 38.3% | 54.6% | 42.4% | 9.5e-06 |
| semi_nonnegative | 303 | 0.817 | 40.7% | 51.8% | 42.0% | 1.1e-05 |
| relu_signed | 101 | 0.919 | 17.4% | 37.1% | 36.5% | 7.6e-06 |
| relu_signed | 202 | 0.901 | 21.5% | 38.0% | 30.7% | 1e-05 |
| relu_signed | 303 | 0.918 | 17.6% | 34.2% | 33.0% | 9.5e-06 |
| true_transformer | 101 | 0.852 | 32.7% | 37.2% | 17.4% | 9.5e-06 |
| true_transformer | 202 | 0.856 | 32.1% | 36.3% | 13.1% | 9.5e-06 |
| true_transformer | 303 | 0.864 | 29.2% | 31.8% | 15.3% | 9.5e-06 |

## Historical v1 final-layer control

The original 3,999 noun positions include exercises and partial words. These models were trained on v2. The historical gap keeps the old unscaled selected-minus-control specificity metric for comparison.

| Model | Seed | Raw CE | Historical CE gap | Raw mass | Historical mass gap |
|---|---:|---:|---:|---:|---:|
| semi_nonnegative | 101 | +0.00472 | +0.01229 | +0.3165 | +0.2118 |
| semi_nonnegative | 202 | -0.01919 | +0.00606 | -0.2239 | -0.0399 |
| semi_nonnegative | 303 | +0.07244 | +0.07046 | +1.3727 | +1.2127 |
| relu_signed | 101 | +0.04801 | +0.06925 | +0.6976 | +0.7606 |
| relu_signed | 202 | +0.00745 | +0.00685 | +0.2084 | +0.1331 |
| relu_signed | 303 | +0.07423 | +0.07623 | +1.1803 | +0.9980 |
| true_transformer | 101 | +0.01815 | +0.01268 | +0.0788 | +0.0595 |
| true_transformer | 202 | +0.04011 | +0.02431 | +0.3936 | +0.4225 |
| true_transformer | 303 | +0.02603 | +0.01587 | +0.2483 | -0.0404 |

## Document coverage

Selection drew 2,048 first mentions from 1,989 wave-one training documents. Below, each word is followed by the number of distinct validation documents in which it occurs.

| Category | Words and document counts |
|---|---|
| Animals | dog (136), cat (127), bird (97), fish (18), bear (17), frog (10), mouse (17), rabbit (19) |
| Food | food (58), cake (20), apple (9), dinner (5), fruit (4), cookies (6), bread (4), milk (3) |
| People | girl (242), boy (162), friend (196), mom (162), man (34), dad (36), lady (8), sister (11) |
| Places | park (119), house (89), town (25), forest (44), garden (23), yard (21), store (24), kitchen (23) |
| Body | hands (33), face (35), eyes (29), head (22), mouth (11), nose (13), legs (6), hair (8) |
| Colors | red (68), blue (35), green (36), yellow (25), white (13), pink (10), brown (6), black (6) |
| Feelings | happy (545), sad (207), scared (79), excited (103), surprised (67), proud (54), angry (14), worried (8) |
| Motion | went (348), ran (130), walked (57), jumped (49), flew (64), climbed (26), swam (15), hopped (18) |

Words vary in frequency, part of speech and typical surrounding text. Ablation effects can reflect copying or familiar phrasing. Neither a static readout direction nor a category-level effect by itself proves a dedicated semantic unit.

[Methods](METHODS.md) · [Frozen inventory](lexicon.json) · [Summary and hashes](results.json) · [Scoring](../../../phase1_features.py) · [Interventions](../../../phase1_features_core.py)
