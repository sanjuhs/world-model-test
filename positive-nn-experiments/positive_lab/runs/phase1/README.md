# Phase 1 · Width 64 on the first v2 wave

**Signed ReLU had the lowest mean prose perplexity at 14.74.** Neither returning model cleared both comprehension checks in every seed. All models remain at 128 tokens of context. No larger run was launched.

[Interactive results](index.html) · [Review brief](GEMINI_REVIEW.md) · [Protocol](../../PHASE1.md) · [Measured results](results.json) · [Reproduction](REPRODUCE.md) · [Legacy cleanup](LEGACY_CLEANUP.md)

## Matched language quality

Nine models trained from scratch. Each saw the same sequence of 10,000,536 v2 targets in 7,002 updates. All have eight layers, four heads and 922,688 parameters. The signed ReLU model and GELU Transformer share initial weights within each seed. Semi clips its MLP output weights to zero wherever negative, both at initialization and after every update. All scores are on validation. No test split was scored.

Lower perplexity is better. Means are geometric means across seeds. Prose pools 137,073 tokens from stories, dialogue and creative writing. Overall includes 218,669 targets and counts exercise prompts. Answer CE isolates 2,803 answer tokens through the end marker in 636 social and comprehension questions.

| Model | Prose | Overall | Stories | Dialogue | Creative | Exercises | Top-1 | Answer CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Semi mean | 15.330 | 22.320 | 16.585 | 13.617 | 17.991 | 41.951 | 44.87% | 1.2682 |
| Signed ReLU mean | 14.737 | 21.955 | 15.916 | 13.083 | 17.455 | 42.892 | 45.30% | 1.2504 |
| Transformer mean | 17.033 | 24.291 | 18.244 | 15.256 | 20.125 | 44.097 | 43.33% | 1.3460 |
| Semi 101 | 15.070 | 22.132 | 16.339 | 13.382 | 17.555 | 42.212 | 45.03% | 1.2730 |
| Signed ReLU 101 | 14.714 | 21.734 | 15.939 | 13.005 | 17.519 | 41.853 | 45.45% | 1.1476 |
| Transformer 101 | 17.124 | 24.037 | 18.295 | 15.345 | 20.402 | 42.488 | 43.37% | 1.3320 |
| Semi 202 | 15.359 | 22.157 | 16.554 | 13.692 | 18.033 | 41.005 | 44.73% | 1.2279 |
| Signed ReLU 202 | 14.681 | 21.355 | 15.837 | 13.074 | 17.251 | 40.078 | 45.20% | 1.2987 |
| Transformer 202 | 16.985 | 24.389 | 18.297 | 15.176 | 19.804 | 44.784 | 43.28% | 1.3879 |
| Semi 303 | 15.566 | 22.674 | 16.868 | 13.781 | 18.393 | 42.653 | 44.86% | 1.3036 |
| Signed ReLU 303 | 14.817 | 22.802 | 15.971 | 13.170 | 17.597 | 47.043 | 45.24% | 1.3049 |
| Transformer 303 | 16.991 | 24.450 | 18.142 | 15.247 | 20.174 | 45.065 | 43.35% | 1.3181 |

Differences use natural logs. Negative differences favor the first model. The 95% bootstrap intervals resample the 740 matched validation documents, holding the three trained seeds fixed. They describe document sampling uncertainty only.

| Prose comparison | 101 ΔCE | 202 ΔCE | 303 ΔCE | Mean ΔCE | Δ PPL | 95% interval for ΔCE |
|---|---:|---:|---:|---:|---:|---:|
| Semi minus Signed ReLU | +0.02392 | +0.04516 | +0.04933 | +0.03947 | +4.03% | +0.03617 to +0.04268 |
| Signed ReLU minus Transformer | -0.15171 | -0.14579 | -0.13688 | -0.14479 | -13.48% | -0.14894 to -0.14065 |
| Semi minus Transformer | -0.12779 | -0.10063 | -0.08756 | -0.10532 | -10.00% | -0.10921 to -0.10147 |

Semi did not meet the requirement for a fourth initialization control. No such model was trained.

## Can a changed fact change the generated answer?

Exact answers require greedy generation including the end marker. A family requires every variant correct. There are 294 two-answer and 12 four-answer families. Counting each unordered pair gives 366 changed-answer pairs. The fixed-question control cannot solve a complete family. Choice uses likelihood among the family candidates. It provides an easier diagnostic.

| Model | Exact /636 | Families /306 | v2 pairs /366 | Choice /636 | Choice families /306 | Choice pairs /366 | v1 pairs /139 | v1 passage gain (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Semi 101 | 85 | 0 | 1 | 305 | 3 | 4 | 0 | +0.07 |
| Signed ReLU 101 | 77 | 0 | 1 | 317 | 18 | 20 | 0 | +0.38 |
| Transformer 101 | 83 | 1 | 1 | 302 | 4 | 4 | 0 | +0.24 |
| Semi 202 | 75 | 0 | 1 | 307 | 6 | 7 | 0 | +0.34 |
| Signed ReLU 202 | 90 | 1 | 2 | 310 | 10 | 11 | 0 | +0.34 |
| Transformer 202 | 76 | 0 | 0 | 303 | 7 | 7 | 0 | +0.00 |
| Semi 303 | 80 | 0 | 1 | 310 | 10 | 10 | 0 | +0.17 |
| Signed ReLU 303 | 56 | 0 | 0 | 305 | 5 | 5 | 0 | +0.00 |
| Transformer 303 | 71 | 2 | 2 | 309 | 6 | 7 | 0 | +0.14 |

### Same-seed comparison to the original v1-trained model

Each entry reads earlier → current. Both exact v2 families and v1 pairs must increase in every seed for a model to clear the screen. The v1 check uses two different passages of equal length, an identical question and different correct answers. It measures transfer back to the old corpus. The signed ReLU control has no earlier matched reference. Prior and current models trained from scratch on different corpora with different update counts and corpus-specific initial biases.

| Model | v2 exact | v2 families | v2 pairs | v1 pairs | Both improved |
|---|---:|---:|---:|---:|---:|
| Semi 101 | 13 → 85 | 0 → 0 | 1 → 1 | 1 → 0 | Miss |
| Transformer 101 | 6 → 83 | 0 → 1 | 0 → 1 | 2 → 0 | Miss |
| Semi 202 | 7 → 75 | 0 → 0 | 0 → 1 | 3 → 0 | Miss |
| Transformer 202 | 11 → 76 | 0 → 0 | 0 → 0 | 3 → 0 | Miss |
| Semi 303 | 10 → 80 | 0 → 0 | 1 → 1 | 2 → 0 | Miss |
| Transformer 303 | 9 → 71 | 0 → 2 | 0 → 2 | 6 → 0 | Miss |

### Where does free generation fail?

Wrong alternative means the model generated a different answer from the same family. Outside means the response matched none of the candidates exactly, including punctuation and the end marker. Repeated counts families where the model gave the same known answer after every edit.

| Model | Correct /636 | Wrong alternative /636 | Outside /636 | Repeated /306 | All outside /306 |
|---|---:|---:|---:|---:|---:|
| Semi 101 | 85 | 102 | 449 | 77 | 218 |
| Signed ReLU 101 | 77 | 104 | 455 | 68 | 221 |
| Transformer 101 | 83 | 106 | 447 | 75 | 217 |
| Semi 202 | 75 | 96 | 465 | 63 | 221 |
| Signed ReLU 202 | 90 | 90 | 456 | 72 | 215 |
| Transformer 202 | 76 | 86 | 474 | 62 | 221 |
| Semi 303 | 80 | 99 | 457 | 67 | 220 |
| Signed ReLU 303 | 56 | 79 | 501 | 49 | 245 |
| Transformer 303 | 71 | 87 | 478 | 61 | 230 |

Across nine runs, 594 of 693 correct answers (85.7%) came from families where the model repeated the same candidate for every passage. Each such family has exactly one correct response. These counts pool repeated evaluations of the same validation questions.

[Complete error analysis](qa_errors/README.md) · [Candidate rankings after passage changes](qa_errors/MENTIONS.md)

### Question and passage controls

Question only removes the passage on v2. The v1 comparison replaces the original passage with a length-matched alternative for each of 2,909 prompts. Positive log probability gain favors the correct passage. Both exact columns for v1 count whole answers.

| Model | v2 question only /636 | v2 intact /636 | v1 shuffled /2909 | v1 intact /2909 | v1 log probability gain |
|---|---:|---:|---:|---:|---:|
| Semi 101 | 0 | 85 | 3 | 5 | +0.6262 |
| Signed ReLU 101 | 1 | 77 | 16 | 27 | +0.6116 |
| Transformer 101 | 0 | 83 | 14 | 21 | +0.5806 |
| Semi 202 | 2 | 75 | 7 | 17 | +0.6257 |
| Signed ReLU 202 | 2 | 90 | 6 | 16 | +0.6133 |
| Transformer 202 | 2 | 76 | 14 | 14 | +0.6499 |
| Semi 303 | 6 | 80 | 6 | 11 | +0.6270 |
| Signed ReLU 303 | 0 | 56 | 6 | 6 | +0.6013 |
| Transformer 303 | 2 | 71 | 19 | 23 | +0.6613 |

## Attention and state geometry

Effective rank uses the squared singular-value spectrum without centering. Top energy measures concentration in the first direction. Loss increases after replacing attention updates with their training means measure the usefulness of input-dependent updates. Positive values indicate a cost.

| Model | L8 rank | Top energy | Median VO 2–8 | ΔCE 2–8 | ΔCE 3–8 |
|---|---:|---:|---:|---:|---:|
| Semi 101 | 38.59 | 12.3% | 18.76 | +1.5397 | +1.2245 |
| Signed ReLU 101 | 35.69 | 14.9% | 18.30 | +1.5225 | +1.1026 |
| Transformer 101 | 35.17 | 16.0% | 15.13 | +0.9775 | +0.7790 |
| Semi 202 | 39.31 | 10.2% | 15.47 | +1.5241 | +1.0396 |
| Signed ReLU 202 | 31.89 | 18.4% | 17.50 | +1.4789 | +0.7774 |
| Transformer 202 | 36.57 | 14.8% | 17.16 | +1.0982 | +0.7138 |
| Semi 303 | 38.52 | 12.2% | 16.47 | +1.3866 | +1.0641 |
| Signed ReLU 303 | 29.85 | 22.1% | 16.64 | +1.4796 | +0.8134 |
| Transformer 303 | 35.47 | 15.5% | 16.61 | +0.9936 | +0.7470 |

## Feature interventions

Each row averages three seeds. Positive effects mean removal hurt the measured outcome. Raw removes the selected units. Adjusted subtracts a control removal after matching perturbation energy on training prefixes. Specificity additionally subtracts the change on other categories. CE uses nats per word and mass uses percentage points. Effective counts are out of 256 units on the word probe. Vocabulary rankings are descriptive.

| Model and layer | Effective units | Selectivity | Raw CE | Adjusted CE | Raw mass | Adjusted mass | CE specificity | Mass specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Semi L2–7 | 4.04 | +0.666 | +0.09103 | +0.05929 | +1.42409 | +0.95967 | +0.06759 | +0.92158 |
| Signed ReLU L2–7 | 8.67 | +0.654 | +0.06151 | +0.04841 | +1.14026 | +0.91613 | +0.05252 | +0.87836 |
| Transformer L2–7 | 38.36 | +0.307 | +0.01513 | +0.01206 | +0.19541 | +0.17521 | +0.01290 | +0.16458 |
| Semi L8 | 8.36 | +0.621 | +0.10236 | +0.08719 | +0.64506 | +0.48765 | +0.09810 | +0.48106 |
| Signed ReLU L8 | 25.85 | +0.695 | +0.17589 | +0.13935 | +1.52102 | +1.47927 | +0.15063 | +1.39578 |
| Transformer L8 | 24.24 | +0.456 | +0.11252 | +0.08839 | +0.38938 | +0.26430 | +0.09505 | +0.25178 |

[Full v1 and v2 audit by layer and seed](features/README.md) · [Methods](features/METHODS.md) · [Frozen word list](features/lexicon.json)

### Sensitivity to intervention size

Training energy matching left differences on validation. A [secondary check](features/DOSE.md) matched intervention lengths on every prefix in layers 2–7 by reducing the larger edit. These smaller interventions retain only a fraction of the original energy.

| Model | ΔCE, nats | Δ mass, pp | Energy retained |
|---|---:|---:|---:|
| Semi | +0.00825 | +0.132 | 8.9% |
| Signed ReLU | +0.00742 | +0.095 | 15.5% |
| Transformer | +0.00295 | +0.043 | 21.4% |

## Strict language model · one seed

Both models trained on the same 10,001,748 v1 targets with log-count bias and 3% training label smoothing. They share the original 0.04 density for V and O and direct output orientation. Only Q/K sharing changed. Rank and attention are measured on v1.

| Strict model | Weights | Overall | Prose | L8 rank | Top energy | ΔCE 2–8 | v2 prose | v1 pairs | v2 pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Asymmetric | 791,553 | 70.26 | 32.35 | 5.92 | 66.8% | +0.7167 | 43.54 | 0 | 0 |
| Tied Q/K | 758,785 | 75.21 | 38.78 | 4.84 | 71.0% | +0.8171 | 51.29 | 0 | 0 |

[Strict comparison and checks](strict/README.md)

## Supervised retrieval · one seed

These separate models used the same 3,122 updates. The gate requires all six answers correct on at least 361 of 450 scenes. Changed counts predictions that changed when the owners cycled. Both counts answers correct under both assignments. The prompt control added 0.25 times mean next-token prompt loss and preserved the original answer loss.

| Model | Half /450 | Final /450 | Answers /2700 | Middle /900 | Changed /2700 | Both /2700 | Four owners /450 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent Q and K | 168 | 275 | 2410 | 769 | 2479 | 2212 | 131 | Fail |
| Equal start, then separate | 0 | 0 | 874 | 292 | 6 | 0 | 0 | Fail |
| Always tied | 395 | 437 | 2687 | 889 | 2687 | 2671 | 372 | Pass |
| Semi, answer only | 0 | 0 | 902 | 319 | 56 | 5 | 0 | Fail |
| Semi, plus prompt loss | 0 | 0 | 901 | 307 | 17 | 8 | 0 | Fail |

[Binding controls and reference hashes](binding/README.md) · [All fixed-prompt samples](SAMPLES.md) · [Frozen model scores](scores/)
