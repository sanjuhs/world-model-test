# Does copying first help B?

**There was no reliable advantage to presenting all copying lessons first.** Both schedules produced near-perfect runs and runs that answered almost no pairs correctly. The direction of the difference reversed across seeds. Interleaving produced three strong B runs out of five, below the original four-run reproducibility target. Copying first produced one.

## B results by seed

Each of 1,000 test pairs contains two prompts with the owners swapped. Both predictions must be correct. A strong run needs at least 90% pairs and at least 95% individual accuracy.

| Seed | Copying first | Interleaved | Difference in percentage points |
|---|---:|---:|---:|
| 17 | 29.0% | 0.1% | +28.9 |
| 29 | 77.9% | 0.0% | +77.9 |
| 41 | 0.0% | 99.9% | −99.9 |
| 53 | 88.0% | 99.7% | −11.7 |
| 67 | 99.9% | 99.4% | +0.5 |

The median of the five paired differences was +0.5 points. The separate column medians come from different seeds and give a different impression. With five seeds and large reversals, a schedule recommendation would be premature.

## Additional measurements

Each percentage below is the median over five seeds. The four-answer columns require correct retrieval for both owners and both clause orders on each of 1,892 distinct stories. For both shorter prompts, wording and length change together.

| Model and order | Strong | Individual | Pairs | Four, 14 tokens | Four, 13 tokens | Four, 12 tokens |
|---|---:|---:|---:|---:|---:|---:|
| B, copying first | 1/5 | 88.6% | 77.9% | 72.67% | 0% | 0% |
| B, interleaved | 3/5 | 99.7% | 99.4% | 99.00% | 0% | 0% |
| Signed, copying first | 4/5 | 99.5% | 99.0% | 98.52% | 0.69% | 6.87% |
| Signed, interleaved | 4/5 | 99.6% | 99.2% | 98.94% | 91.97% | 42.44% |

The original B model uses divisive competition without thresholds. Each arm saw exactly the same minibatches and 499,200 input tokens per seed, including identical final 100 two-owner batches. Both included simple copying, so this experiment isolates order and cannot tell us whether adding copying lessons helped. The test set was previously explored.

[Protocol written before launch](PROTOCOL.md) · [Per-seed scores and hashes](summary.json) · [Training code](../../b_curriculum.py) · [Verification](../../test_b_curriculum.py)

Run from the experiment directory. The trainer reuses matching saved checkpoints. The tests independently replay every saved checkpoint against the original pairs and the three question frames.

```sh
.venv/bin/python -B -m positive_lab.b_curriculum
.venv/bin/python -B -m unittest positive_lab.test_b_curriculum
```
