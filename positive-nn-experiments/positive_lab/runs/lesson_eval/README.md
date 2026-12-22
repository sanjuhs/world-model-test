# Can a short grammar lesson transfer to new words?

**The fully nonnegative model B missed the target.** Each of three seeds had to solve 60 or more of the 120 new groups and beat a model given only the grammar lesson by at least 18 groups. Every group requires all four choices to be correct.

> The cat beside the boat …
>
> The cats beside the boat …
>
> The cat beside the boats …
>
> The cats beside the boats …

The intended verbs in order are “is”, “are”, “is” and “are”. The nouns in this example were familiar in pretraining. Neither cat nor boat appeared in the lesson. No complete prefix in the comparison occurred in the pretraining text. All sentences have the same structure, so a rule looking at just the first noun can succeed.

## Primary comparison

| Seed | Pretraining + lesson | Lesson only | Difference | Passed |
| --- | ---: | ---: | ---: | ---: |
| 101 | 27 | 8 | 19 | No |
| 202 | 31 | 5 | 26 | No |
| 303 | 30 | 19 | 11 | No |

## What transferred?

The earlier [frozen-model probe](../agreement/README.md) became the teaching set. Starting from each of 18 pretrained language models and 18 fresh eight-layer controls, we ran 160 updates. Each model saw all 1,280 teaching prompts four times, with the same batch order. The loss used the correct next verb across all 4,096 tokens. Evaluation compares “is” against “are”. Ties fail.

The table shows the mean percentage of complete four-prompt groups across three seeds. Before is the pretrained model on the new subjects and places, before any lessons. The next four columns start from those same models after the lesson, with 320, 200, 192 and 120 groups. The last column gives the fresh controls on the same 120 new groups after identical instruction.

| Model | Before | Familiar | New place | New subject | Both new | Lesson only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | 0.28% | 100.00% | 100.00% | 52.26% | 49.72% | 23.06% |
| A | 0.28% | 100.00% | 93.17% | 41.32% | 26.11% | 0.28% |
| B | 0.28% | 100.00% | 99.83% | 37.33% | 24.44% | 8.89% |
| C | 0.00% | 100.00% | 80.17% | 39.58% | 15.00% | 4.72% |
| tied_signed | 0.83% | 100.00% | 100.00% | 45.66% | 41.67% | 20.28% |
| tied_B | 0.83% | 100.00% | 96.17% | 33.51% | 23.61% | 10.56% |

## Did ordinary story prediction suffer?

These columns measure the pretrained models after instruction on new subjects in new locations. An individual choice needs the correct verb to beat the alternative. A pair requires both subject forms correct with the same ending. Rank one requires the correct verb to be a highest-scoring token out of all 4,096 tokens. Many other next words would also be possible in natural text.

The prose column measures the increase in loss on fourth-stage validation stories relative to the original pretrained model. Positive values mean worse prediction. The last column counts feedforward units that never exceeded 0.000001 during fourth-stage validation, summed over all three adapted models of each type.

| Model | Choice | Pair | Rank one | Prose Δ (nats/token) | Silent units |
| --- | ---: | ---: | ---: | ---: | ---: |
| signed | 73.89% | 54.58% | 73.89% | +2.909 | 0 / 3,072 |
| A | 65.90% | 35.83% | 65.69% | +7.044 | 0 / 3,072 |
| B | 58.75% | 34.03% | 58.75% | +13.823 | 0 / 3,072 |
| C | 61.60% | 29.72% | 58.12% | +7.645 | 0 / 7,680 |
| tied_signed | 73.19% | 51.53% | 73.19% | +0.783 | 0 / 7,680 |
| tied_B | 62.85% | 34.44% | 62.85% | +9.713 | 0 / 7,680 |

**Specialization warning.** Mean prose loss rose by more than 0.10 nats per token for signed, A, B, C, tied_signed, tied_B. Keep the original language checkpoints for general text.

## All seeds

The two columns on the left give complete groups out of 120 before and after the lesson, starting from the pretrained model. The third uses the freshly initialized model after the lesson. Prose loss uses the same validation stories before and after the lesson, in nats per token.

| Model | Seed | Before | After | Lesson only | Prose before | Prose after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | 101 | 1 | 53 | 28 | 3.177 | 6.262 |
| signed | 202 | 0 | 62 | 31 | 3.162 | 6.932 |
| signed | 303 | 0 | 64 | 24 | 3.162 | 5.033 |
| A | 101 | 1 | 22 | 1 | 4.211 | 9.962 |
| A | 202 | 0 | 22 | 0 | 4.137 | 12.931 |
| A | 303 | 0 | 50 | 0 | 4.164 | 10.753 |
| B | 101 | 0 | 27 | 8 | 4.326 | 16.583 |
| B | 202 | 1 | 31 | 5 | 4.328 | 15.903 |
| B | 303 | 0 | 30 | 19 | 4.312 | 21.948 |
| C | 101 | 0 | 29 | 8 | 4.090 | 10.670 |
| C | 202 | 0 | 4 | 4 | 4.050 | 14.115 |
| C | 303 | 0 | 21 | 5 | 4.083 | 10.374 |
| tied_signed | 101 | 0 | 40 | 23 | 3.416 | 4.104 |
| tied_signed | 202 | 0 | 38 | 35 | 3.471 | 4.263 |
| tied_signed | 303 | 3 | 72 | 15 | 3.513 | 4.381 |
| tied_B | 101 | 0 | 32 | 13 | 4.122 | 16.206 |
| tied_B | 202 | 2 | 32 | 6 | 4.067 | 12.430 |
| tied_B | 303 | 1 | 21 | 19 | 4.082 | 12.774 |

## Can we read number at the noun itself?

An external classifier sees both forms of the 40 teaching nouns. It then predicts the number of 24 other noun pairs. The score requires both forms correct. We read the subject itself, before any later words can influence it. A single coordinate is selected on teaching nouns alone. The other classifier compares the distances to the two class averages using all 64 coordinates. Both methods receive labels. Neither measures whether the model uses those labels in a sentence.

Using only four log token counts per noun, the single-coordinate method scored 12.50% and the class averages scored 12.50%. Token counts include subword uses. The tables below show pretrained starts. The [complete record](summary.json) also includes all randomly initialized versions, selected indices and individual-word margins.

### One coordinate

Layer zero is the embedding. All numbers are percentages, averaged across seeds.

| Model | Lesson | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | before | 34.7 | 31.9 | 36.1 | 41.7 | 44.4 | 45.8 | 37.5 | 37.5 | 38.9 |
| signed | after | 27.8 | 41.7 | 31.9 | 34.7 | 33.3 | 38.9 | 37.5 | 41.7 | 43.1 |
| A | before | 30.6 | 34.7 | 34.7 | 30.6 | 29.2 | 31.9 | 26.4 | 36.1 | 33.3 |
| A | after | 18.1 | 33.3 | 40.3 | 43.1 | 33.3 | 33.3 | 31.9 | 29.2 | 29.2 |
| B | before | 43.1 | 34.7 | 40.3 | 43.1 | 44.4 | 45.8 | 52.8 | 58.3 | 41.7 |
| B | after | 43.1 | 44.4 | 45.8 | 45.8 | 54.2 | 52.8 | 44.4 | 50.0 | 48.6 |
| C | before | 33.3 | 23.6 | 20.8 | 22.2 | 29.2 | 29.2 | 43.1 | 33.3 | 30.6 |
| C | after | 36.1 | 45.8 | 41.7 | 41.7 | 29.2 | 34.7 | 36.1 | 45.8 | 33.3 |
| tied_signed | before | 38.9 | 30.6 | 50.0 | 34.7 | 31.9 | 54.2 | 36.1 | 31.9 | 54.2 |
| tied_signed | after | 37.5 | 44.4 | 37.5 | 40.3 | 43.1 | 41.7 | 38.9 | 50.0 | 51.4 |
| tied_B | before | 34.7 | 37.5 | 31.9 | 36.1 | 31.9 | 43.1 | 40.3 | 34.7 | 31.9 |
| tied_B | after | 38.9 | 29.2 | 19.4 | 27.8 | 26.4 | 31.9 | 27.8 | 20.8 | 25.0 |

### All coordinates

Layer zero is the embedding. All numbers are percentages, averaged across seeds.

| Model | Lesson | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | before | 54.2 | 51.4 | 51.4 | 52.8 | 52.8 | 51.4 | 43.1 | 41.7 | 45.8 |
| signed | after | 58.3 | 52.8 | 54.2 | 44.4 | 48.6 | 47.2 | 47.2 | 47.2 | 45.8 |
| A | before | 38.9 | 33.3 | 41.7 | 31.9 | 29.2 | 30.6 | 29.2 | 31.9 | 30.6 |
| A | after | 34.7 | 43.1 | 43.1 | 47.2 | 45.8 | 34.7 | 34.7 | 31.9 | 33.3 |
| B | before | 50.0 | 38.9 | 40.3 | 43.1 | 44.4 | 47.2 | 47.2 | 48.6 | 44.4 |
| B | after | 40.3 | 41.7 | 47.2 | 45.8 | 47.2 | 47.2 | 48.6 | 45.8 | 41.7 |
| C | before | 34.7 | 41.7 | 51.4 | 50.0 | 48.6 | 40.3 | 40.3 | 41.7 | 41.7 |
| C | after | 36.1 | 50.0 | 52.8 | 52.8 | 50.0 | 47.2 | 43.1 | 45.8 | 44.4 |
| tied_signed | before | 50.0 | 56.9 | 61.1 | 51.4 | 58.3 | 61.1 | 59.7 | 63.9 | 59.7 |
| tied_signed | after | 55.6 | 51.4 | 56.9 | 55.6 | 50.0 | 48.6 | 51.4 | 50.0 | 38.9 |
| tied_B | before | 34.7 | 41.7 | 43.1 | 48.6 | 43.1 | 45.8 | 47.2 | 45.8 | 45.8 |
| tied_B | after | 33.3 | 41.7 | 38.9 | 47.2 | 43.1 | 41.7 | 38.9 | 40.3 | 40.3 |

## Limits

This is an exploratory supervised continuation. The same prompts repeat across seeds. The fresh words can occur in pretraining, and the template leaves the subject in a fixed position. The external readouts use a residual coordinate or many coordinates together. They do not identify a dedicated neuron. Each comparison keeps all predefined seeds, tests only the last checkpoint and uses no held-out results to select training examples.

[Protocol](../../NUMBER_LESSONS.md) · [Data](../../NUMBER_TRANSFER_DATA.md) · [Trainer](../../number_lessons.py) · [Frozen evaluation](../../lesson_eval.py) · [Readouts](../../number_readout.py) · [Scoring](../../lesson_report.py) · [Sources and hashes](inputs.json) · [All scores](summary.json)
