# Changing two nonnegative residual updates

**The combined change did not meet the [prespecified criterion](../../RESIDUAL.md).** Fourth-lesson validation loss fell in 1/3 matched runs. The mean change was +0.079927 nats per token. The rule requires lower loss for all three seeds and a mean reduction of at least 0.05.

Compared with `linear_C`, `small_C` multiplies the attention update by 0.25. The `divide_C` model replaces the additive feedforward update with division. The `both_C` model makes both changes. Neural scores use the final exit of the frozen eight-layer checkpoint. The two reference models reuse the verified [Hill validation records](../hill_eval/README.md).

## Fourth-lesson loss changes

Differences use the same seed and are in nats per token. Negative favors the first model. The interaction is the effect of division with reduced attention minus its effect with full attention.

| First | Reference | 101 | 202 | 303 | Mean |
|---|---|---:|---:|---:|---:|
| both_C | linear_C | +0.126953 | +0.120557 | -0.007731 | +0.079927 |
| small_C | linear_C | +0.001682 | +0.132638 | -0.073919 | +0.020134 |
| divide_C | linear_C | +0.120949 | +0.268261 | +0.084581 | +0.157930 |
| both_C | small_C | +0.125272 | -0.012080 | +0.066188 | +0.059793 |
| both_C | divide_C | +0.006005 | -0.147704 | -0.092311 | -0.078004 |
| Interaction | — | +0.004323 | -0.280342 | -0.018393 | -0.098137 |

## Means across three seeds

All models scored 256,834 validation targets, including 102,573 prose and 154,261 exercise tokens. Exercises include prompts, answers and writing. Perplexity pools loss by token within a run before exponentiation and averages the three resulting values. Lower is better.

| Model | All PPL | Prose PPL | Exercise PPL | Lesson 4 PPL | Exact | Whole groups | Silent | Low SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_C | 83.745 | 44.112 | 128.509 | 76.192 | 3.07% | 0.00% | 0.00% | 0.00% |
| small_C | 81.798 | 45.756 | 120.510 | 77.560 | 3.10% | 0.00% | 0.00% | 0.00% |
| divide_C | 99.588 | 43.402 | 173.155 | 89.021 | 3.79% | 0.00% | 0.00% | 0.00% |
| both_C | 90.353 | 43.657 | 146.738 | 82.421 | 3.65% | 0.00% | 0.00% | 0.00% |
| signed | 53.539 | 18.272 | 109.428 | 49.329 | 8.50% | 1.23% | 0.16% | 0.16% |
| Bigram | 69.731 | 42.356 | 97.138 | 74.280 | — | — | — | — |

The bigram uses the same valid targets and all 10,001,748 training transitions. Each record starts with BOS and ends with a scored EOS. The unigram adds 0.5 per token type. Each previous-token row adds ten observations distributed according to that unigram. There is one deterministic estimate and no fitted temperature.

## All validation lessons by checkpoint

Exact hits count all 3,088 short questions. A group succeeds only if every answer in it is exact, across 189 matched groups. Greedy exact match checks every next token along the correct prefix, including punctuation and the end marker. No choices are supplied.

| Model | Seed | PPL 1 | PPL 2 | PPL 3 | PPL 4 | CE 4 | All PPL | Prose | Exercises | Hits | Groups | Silent | Low SD | Units |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear_C | 101 | 96.651 | 83.861 | 76.460 | 77.132 | 4.345520 | 83.146 | 45.399 | 124.330 | 123 | 0 | 0 | 0 | 2560 |
| linear_C | 202 | 88.637 | 75.273 | 72.042 | 69.285 | 4.238233 | 75.962 | 42.133 | 112.409 | 105 | 0 | 0 | 0 | 2560 |
| linear_C | 303 | 109.177 | 92.304 | 87.035 | 82.159 | 4.408660 | 92.128 | 44.804 | 148.788 | 56 | 0 | 0 | 0 | 2560 |
| small_C | 101 | 91.976 | 84.454 | 76.595 | 77.262 | 4.347202 | 82.338 | 44.310 | 124.316 | 67 | 0 | 0 | 0 | 2560 |
| small_C | 202 | 90.667 | 82.553 | 76.196 | 79.112 | 4.370871 | 81.956 | 48.894 | 115.542 | 138 | 0 | 0 | 0 | 2560 |
| small_C | 303 | 91.881 | 82.524 | 74.777 | 76.305 | 4.334742 | 81.099 | 44.063 | 121.671 | 82 | 0 | 0 | 0 | 2560 |
| divide_C | 101 | 120.668 | 94.337 | 86.974 | 87.049 | 4.466469 | 96.345 | 44.473 | 161.089 | 96 | 0 | 0 | 0 | 2560 |
| divide_C | 202 | 130.657 | 96.710 | 94.304 | 90.604 | 4.506494 | 101.926 | 43.122 | 180.590 | 106 | 0 | 0 | 0 | 2560 |
| divide_C | 303 | 127.927 | 95.877 | 93.023 | 89.411 | 4.493241 | 100.492 | 42.610 | 177.786 | 149 | 0 | 0 | 0 | 2560 |
| both_C | 101 | 110.057 | 97.558 | 88.150 | 87.573 | 4.472474 | 95.410 | 43.314 | 161.304 | 76 | 0 | 0 | 0 | 2560 |
| both_C | 202 | 102.505 | 82.557 | 81.471 | 78.163 | 4.358791 | 85.674 | 43.667 | 134.114 | 132 | 0 | 0 | 0 | 2560 |
| both_C | 303 | 106.906 | 89.934 | 83.631 | 81.527 | 4.400929 | 89.975 | 43.991 | 144.795 | 130 | 0 | 0 | 0 | 2560 |
| signed | 101 | 71.932 | 50.447 | 46.437 | 50.150 | 3.915016 | 53.914 | 18.547 | 109.609 | 235 | 2 | 1 | 1 | 1024 |
| signed | 202 | 67.261 | 55.446 | 45.853 | 48.673 | 3.885127 | 53.709 | 18.184 | 110.360 | 289 | 4 | 0 | 0 | 1024 |
| signed | 303 | 72.452 | 48.632 | 45.533 | 49.165 | 3.895181 | 52.993 | 18.085 | 108.313 | 263 | 1 | 4 | 4 | 1024 |
| Bigram | — | 71.409 | 65.320 | 68.227 | 74.280 | 4.307846 | 69.731 | 42.356 | 97.138 | — | — | — | — | — |

## Limits and checks

Unit statistics use only scored positions in lesson four. Silent units never exceeded 0.000001. Low SD means a population standard deviation below 0.00001. These counts can overlap. A unit can be active without contributing useful information.

All 36 new stage records passed the checkpoint and source checks. The saved forward audits cover the first and last validation batches of each stage. The largest absolute discrepancy against recorded fourth-lesson loss was 9.72e-08 nats. Only three matched seeds and a previously examined validation set are available. Template shortcuts can inflate exact answers. Independent evaluation is still needed.

[Raw results and hashes](summary.json) · [Evaluator](../../residual_eval.py) · [Training code](../../residual_lm.py)
