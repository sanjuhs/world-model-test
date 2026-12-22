# Which training choices helped?

The answer depends on the architecture and which lessons we score. All comparisons use the same 10,001,748 training targets and 8,102 updates per run. They compare completed eight-layer checkpoints at seeds 101, 202 and 303. Each row changes one training choice. Fixed depth uses more compute.

## Last lesson versus all four

The planned measure was the change in fourth-lesson validation cross-entropy. The pooled test comparison was secondary. The two measures cover different text. Each difference is alternative minus original in nats per token. Negative values favor the alternative. The seed count gives the number of improvements out of three. PPL is mean per-seed perplexity on all 257,515 test targets. Minutes sum training-stage elapsed times per run and average across seeds. Concurrent jobs affect timings.

| Model | Condition | Validation 4 Δ | Seeds | All-test Δ | Seeds | Test PPL | Minutes |
|---|---|---:|---:|---:|---:|---:|---:|
| signed | Growing with early predictions | — | — | — | — | 44.54 | 6.8 |
| signed | Final prediction only | +0.046 | 1/3 | +0.030 | 0/3 | 45.92 | 5.4 |
| signed | Eight layers throughout | -0.054 | 3/3 | -0.032 | 3/3 | 43.13 | 7.5 |
| signed | Shuffled lessons | +0.048 | 1/3 | -0.073 | 3/3 | 41.41 | 6.1 |
| B | Growing with early predictions | — | — | — | — | 123.94 | 7.7 |
| B | Final prediction only | +0.044 | 1/3 | +0.017 | 1/3 | 125.94 | 6.1 |
| B | Eight layers throughout | +0.340 | 0/3 | +0.385 | 0/3 | 181.97 | 8.0 |
| B | Shuffled lessons | -0.207 | 3/3 | -0.334 | 3/3 | 88.61 | 6.4 |
| C | Growing with early predictions | — | — | — | — | 76.22 | 7.5 |
| C | Final prediction only | +0.118 | 0/3 | +0.106 | 0/3 | 84.90 | 6.0 |
| C | Eight layers throughout | +0.086 | 0/3 | +0.059 | 0/3 | 80.85 | 7.7 |
| C | Shuffled lessons | +0.090 | 0/3 | -0.092 | 3/3 | 69.71 | 6.1 |

## What changed when we shuffled the lessons?

The shuffled and staged models start with the same weights within each seed. Mixing rearranges intact minibatches and preserves the number of targets and updates in every phase. Each column below scores the same text in the same final checkpoint comparison. The values are mean changes in test cross-entropy by lesson.

| Model | Lesson 1 | Lesson 2 | Lesson 3 | Lesson 4 |
|---|---:|---:|---:|---:|
| signed | -0.154 | -0.125 | -0.063 | +0.049 |
| B | -0.440 | -0.368 | -0.324 | -0.204 |
| C | -0.134 | -0.170 | -0.129 | +0.064 |

Each test lesson contributes about a quarter of the pooled targets. The last training lesson accounts for about 40% of training targets. A result on the last lesson alone can therefore give a different recommendation from the full test. These are comparisons on one small curriculum. The experiment cannot separate when content was last seen from the effects of difficulty or lesson order.

## Checks

Verified 45 final checkpoint hashes against the saved evaluation, 180 stage metadata hashes, the presence of each intermediate checkpoint, the evaluation inputs and the training schedule. Recomputed token totals, cross-entropy, perplexity and accuracy from saved sums for every model and both baselines. No text was decoded or scored again.

[Protocol](../../CONTROLS.md) · [Paired numbers](summary.json) · [Individual tests](../final_exam/README.md) · [Verifier](../../control_audit.py)
