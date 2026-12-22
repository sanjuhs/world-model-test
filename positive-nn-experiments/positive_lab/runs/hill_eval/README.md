# Hill activation comparison on validation data

**Hill C does not meet the [practical improvement criterion](../../HILL.md).** Fourth-stage loss was lower than C on 1 of 3 seeds. The mean difference was +0.001384 nats per token. The protocol requires lower loss on all three seeds and a mean reduction of at least 0.05.

All 24 frozen eight-layer models saw the same 256,834 validation targets across four lessons, including 102,573 in passages and 154,261 in exercises. Exact answers cover 3,088 short questions. Each of 189 matched groups requires every answer to be correct.

## Fourth-stage cross-entropy differences

Each cell is the first model’s cross-entropy minus the reference model’s on the same seed, in nats per token. Negative values favor the first model. Positive values favor the reference. Three paired runs give a descriptive comparison with no significance claim.

| Model | Reference | 101 | 202 | 303 | Mean | Lower / equal / higher |
|---|---|---:|---:|---:|---:|---:|
| hill_C | C | -0.039417 | +0.007792 | +0.035778 | +0.001384 | 1 / 0 / 2 |
| hill_C | linear_C | +0.039081 | +0.137280 | -0.043560 | +0.044267 | 1 / 0 / 2 |
| hill_C | tied_B | -0.077928 | -0.129243 | -0.223310 | -0.143494 | 3 / 0 / 0 |
| hill_C | signed | +0.469586 | +0.490387 | +0.469920 | +0.476631 | 0 / 0 / 3 |
| hill_A | A | -0.114352 | -0.051760 | -0.155796 | -0.107303 | 3 / 0 / 0 |

## Means across three seeds

Lower perplexity (PPL) is better. Within a run, losses are pooled by token count before exponentiation. This table averages the three per-run values. The exercise column includes the complete prompts and answers for both short questions and writing.

| Model | All PPL | Prose PPL | Exercise PPL | Stage 4 PPL | Exact | Whole groups | Silent | Low SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hill_C | 86.262 | 43.738 | 135.512 | 79.448 | 2.26% | 0.71% | 0.00% | 0.00% |
| linear_C | 83.745 | 44.112 | 128.509 | 76.192 | 3.07% | 0.00% | 0.00% | 0.00% |
| hill_A | 100.247 | 46.329 | 167.507 | 97.702 | 2.63% | 0.18% | 0.00% | 0.00% |
| signed | 53.539 | 18.272 | 109.428 | 49.329 | 8.50% | 1.23% | 0.16% | 0.16% |
| A | 112.132 | 49.505 | 193.275 | 108.766 | 2.02% | 0.00% | 0.00% | 0.00% |
| B | 146.202 | 57.201 | 274.035 | 137.094 | 3.13% | 0.00% | 0.00% | 0.00% |
| C | 86.829 | 45.420 | 133.683 | 79.396 | 3.38% | 0.18% | 0.00% | 0.00% |
| tied_B | 102.661 | 45.852 | 175.763 | 91.830 | 3.38% | 0.00% | 0.00% | 0.00% |

## Individual checkpoints

| Model | Seed | All PPL | Prose PPL | Exercise PPL | Stage 4 CE | Stage 4 PPL | Exact hits | Whole groups | Silent | Low SD | Units | Training min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hill_C | 101 | 86.785 | 44.516 | 135.277 | 4.384602 | 80.206 | 62 | 0 | 0 | 0 | 2560 | 8.9 |
| hill_C | 202 | 85.388 | 42.708 | 135.351 | 4.375514 | 79.481 | 66 | 0 | 0 | 0 | 2560 | 8.1 |
| hill_C | 303 | 86.615 | 43.990 | 135.907 | 4.365100 | 78.657 | 81 | 4 | 0 | 0 | 2560 | 7.8 |
| linear_C | 101 | 83.146 | 45.399 | 124.330 | 4.345520 | 77.132 | 123 | 0 | 0 | 0 | 2560 | 6.7 |
| linear_C | 202 | 75.962 | 42.133 | 112.409 | 4.238233 | 69.285 | 105 | 0 | 0 | 0 | 2560 | 6.3 |
| linear_C | 303 | 92.128 | 44.804 | 148.788 | 4.408660 | 82.159 | 56 | 0 | 0 | 0 | 2560 | 6.2 |
| hill_A | 101 | 100.814 | 47.423 | 166.459 | 4.602612 | 99.744 | 98 | 0 | 0 | 0 | 1024 | 7.6 |
| hill_A | 202 | 102.072 | 46.144 | 173.047 | 4.600376 | 99.522 | 42 | 0 | 0 | 0 | 1024 | 7.1 |
| hill_A | 303 | 97.855 | 45.421 | 163.014 | 4.541602 | 93.841 | 104 | 1 | 0 | 0 | 1024 | 6.9 |
| signed | 101 | 53.914 | 18.547 | 109.609 | 3.915016 | 50.150 | 235 | 2 | 1 | 1 | 1024 | 6.6 |
| signed | 202 | 53.709 | 18.184 | 110.360 | 3.885127 | 48.673 | 289 | 4 | 0 | 0 | 1024 | 7.5 |
| signed | 303 | 52.993 | 18.085 | 108.313 | 3.895181 | 49.165 | 263 | 1 | 4 | 4 | 1024 | 6.4 |
| A | 101 | 112.395 | 51.733 | 188.283 | 4.716964 | 111.828 | 38 | 0 | 0 | 0 | 1024 | 7.3 |
| A | 202 | 107.359 | 47.766 | 183.952 | 4.652136 | 104.809 | 68 | 0 | 0 | 0 | 1024 | 7.8 |
| A | 303 | 116.642 | 49.017 | 207.591 | 4.697398 | 109.661 | 81 | 0 | 0 | 0 | 1024 | 6.6 |
| B | 101 | 129.929 | 57.071 | 224.535 | 4.812520 | 123.041 | 83 | 0 | 0 | 0 | 1024 | 7.8 |
| B | 202 | 147.826 | 57.669 | 276.426 | 4.946324 | 140.657 | 118 | 0 | 0 | 0 | 1024 | 8.1 |
| B | 303 | 160.851 | 56.863 | 321.144 | 4.994402 | 147.585 | 89 | 0 | 0 | 0 | 1024 | 7.1 |
| C | 101 | 91.750 | 46.050 | 145.100 | 4.424019 | 83.431 | 111 | 0 | 0 | 0 | 2560 | 7.8 |
| C | 202 | 85.081 | 44.483 | 130.950 | 4.367722 | 78.864 | 106 | 1 | 0 | 0 | 2560 | 7.7 |
| C | 303 | 83.655 | 45.727 | 125.000 | 4.329322 | 75.893 | 96 | 0 | 0 | 0 | 2560 | 7.1 |
| tied_B | 101 | 96.557 | 46.631 | 156.666 | 4.462530 | 86.707 | 132 | 0 | 0 | 0 | 2560 | 9.5 |
| tied_B | 202 | 102.784 | 45.118 | 177.701 | 4.504756 | 90.446 | 89 | 0 | 0 | 0 | 2560 | 9.0 |
| tied_B | 303 | 108.641 | 45.808 | 192.922 | 4.588411 | 98.338 | 92 | 0 | 0 | 0 | 2560 | 9.0 |

## Interpretation

The final model exit supplies all scores. Exact match checks every greedy token including punctuation and EOS over the full vocabulary. A correct paraphrase can fail this test. Existing social templates admit shortcuts, so a correct group alone cannot establish reasoning.

Activity uses only scored fourth-stage positions, excluding padding and repeated context. A silent feedforward unit never exceeds 0.000001. Low SD means population standard deviation below 0.00001. The counts can overlap. A positive activation may stay almost constant, and scales differ between model families. Activity alone cannot establish interpretability.

Training minutes sum the recorded elapsed times of four local stages. Thread counts and concurrent jobs may differ, limiting speed comparisons.

All parameters and saved buffers, including thresholds, were checked for equality before and after scoring. The largest absolute difference between recomputed fourth-stage loss and the stored training report was 4.6e-08 nats per token.

[Full results and hashes](summary.json) · [Evaluator](../../hill_eval.py)
