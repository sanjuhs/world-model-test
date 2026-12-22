# Does changing the loss improve answers?

Exploratory continuation using 24,576 existing training questions and 958,054 input positions. Whole-sequence training supervises every position. Answer-only training supervises 94,349 positions. Each uses the same batches and 1,024 updates. These are **validation** results from a follow-up experiment. Original pretraining checkpoints are preserved.

A group passes only when every related answer is correct. Exact answers include punctuation and the stop token. Prose loss is measured on the same fourth-stage validation stories in nats per token, with smaller values better. Each cell averages the completed seeds. Only fully matched three-way comparisons enter this table.

| Model | Seeds | Condition | Exact / 3,088 | Complete groups / 189 | Prose loss | Silent units |
|---|---:|---|---:|---:|---:|---:|
| signed | 3 | original | 8.50% | 1.23% | 3.1672 | 0.16% |
| signed | 3 | whole | 10.00% | 0.53% | 4.1556 | 0.20% |
| signed | 3 | answer | 12.20% | 1.94% | 3.8505 | 0.20% |
| A | 3 | original | 2.02% | 0.00% | 4.1708 | 0.00% |
| A | 3 | whole | 2.71% | 0.00% | 5.5106 | 0.00% |
| A | 3 | answer | 3.80% | 0.35% | 5.7667 | 0.00% |
| B | 3 | original | 3.13% | 0.00% | 4.3220 | 0.00% |
| B | 3 | whole | 4.08% | 0.00% | 5.7982 | 0.00% |
| B | 3 | answer | 5.36% | 0.18% | 5.7098 | 0.00% |
| C | 3 | original | 3.38% | 0.18% | 4.0743 | 0.00% |
| C | 3 | whole | 4.23% | 0.18% | 5.8769 | 0.00% |
| C | 3 | answer | 5.76% | 0.18% | 5.8548 | 0.00% |
| tied_B | 3 | original | 3.38% | 0.00% | 4.0901 | 0.00% |
| tied_B | 3 | whole | 3.55% | 0.71% | 5.9417 | 0.00% |
| tied_B | 3 | answer | 5.53% | 0.35% | 5.9470 | 0.00% |
| tied_signed | 3 | original | 6.94% | 1.23% | 3.4667 | 0.00% |
| tied_signed | 3 | whole | 8.44% | 2.65% | 5.6100 | 0.00% |
| tied_signed | 3 | answer | 10.35% | 4.41% | 5.2813 | 0.00% |

## Paired differences for each initialization

Each change is answer-only minus whole-sequence continuation. A positive accuracy change favors answer-only training. A positive prose loss change indicates worse prediction of story text.

| Model | Seed | Exact change, pp | Whole groups gained | Prose loss change |
|---|---:|---:|---:|---:|
| [signed](signed_101.json) | 101 | +0.78 | +2 | -0.2109 |
| [A](A_101.json) | 101 | +1.68 | +0 | +0.4069 |
| [B](B_101.json) | 101 | +0.62 | +1 | -0.1955 |
| [C](C_101.json) | 101 | +0.97 | -1 | -0.0104 |
| [tied_B](tied_B_101.json) | 101 | +2.49 | +1 | +0.1897 |
| [tied_signed](tied_signed_101.json) | 101 | +3.79 | +8 | -0.2270 |
| [signed](signed_202.json) | 202 | +3.01 | +6 | -0.4576 |
| [A](A_202.json) | 202 | +0.52 | +0 | +0.2165 |
| [B](B_202.json) | 202 | +1.88 | +0 | +0.0488 |
| [C](C_202.json) | 202 | +1.59 | +0 | -0.2300 |
| [tied_B](tied_B_202.json) | 202 | +1.26 | +0 | -0.0859 |
| [tied_signed](tied_signed_202.json) | 202 | +0.78 | +2 | -0.3355 |
| [signed](signed_303.json) | 303 | +2.82 | +0 | -0.2470 |
| [A](A_303.json) | 303 | +1.07 | +2 | +0.1448 |
| [B](B_303.json) | 303 | +1.36 | +0 | -0.1185 |
| [C](C_303.json) | 303 | +2.04 | +1 | +0.1742 |
| [tied_B](tied_B_303.json) | 303 | +2.17 | -3 | -0.0880 |
| [tied_signed](tied_signed_303.json) | 303 | +1.17 | +0 | -0.4236 |

[Design](../../ANSWER_LOSS.md) · [Code](../../answer_loss.py)
