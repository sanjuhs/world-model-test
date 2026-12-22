# Which owner does the model choose?  ·  Seed 101

Each of 450 validation scenes pairs three owners with three items. We ask about each owner in both clause orders. Only six correct answers earn credit. These supervised checkpoints are separate from the language models.

| Model | Brief scenes | Full scenes | Brief answers | Picks a listed item | Same answer to all three | Changes with query | Changes on reversal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nonneg_asym` | 1/450 | 1/450 | 33.93% | 100.00% | 78.89% | 14.48% | 18.37% |
| `nonneg_cp` | 309/450 | 310/450 | 93.52% | 99.96% | 0.00% | 93.78% | 9.48% |
| `true_transformer` | 0/450 | 0/450 | 33.07% | 98.19% | 92.44% | 5.07% | 21.19% |
| `semi_nonnegative` | 0/450 | 0/450 | 33.15% | 99.78% | 90.11% | 6.67% | 12.89% |

“Brief” uses the unseen four-word question. “Full” uses a familiar six-word question on the same facts. All percentages use brief questions. The first two percentages cover 2,700 prompts. We count constant predictions over 900 groups of three questions, then compare all 2,700 pairs differing only in the final name. Reversal compares 1,350 pairs with identical queries and the order of the facts reversed.

## Where the answer appears

| Model | Picks first / middle / last / other | Accurate when first / middle / last | Correct in both orders |
|---|---:|---:|---:|
| `nonneg_asym` | 29.67% / 31.48% / 38.85% / 0.00% | 30.56% / 31.89% / 39.33% | 27.63% |
| `nonneg_cp` | 33.89% / 30.26% / 35.81% / 0.04% | 96.67% / 88.11% / 95.78% | 88.89% |
| `true_transformer` | 34.48% / 34.33% / 29.37% / 1.81% | 34.89% / 34.89% / 29.44% | 26.22% |
| `semi_nonnegative` | 37.48% / 30.81% / 31.48% / 0.22% | 37.44% / 30.78% / 31.22% | 29.04% |

Selections cover 2,700 predictions. Accuracy conditions on each target position (900 prompts each). The last column counts 1,350 owner queries. Always choosing one listed position scores exactly one third of prompts and zero scenes. Changing answers with the query is necessary but cannot alone establish correct binding.

## Which questions fail?

| Model | Mistakes | Errors at distances 3 / 4 / 5 | Missed scenes | One / multiple mistakes | Highest observed error rate by name |
|---|---:|---:|---:|---:|---:|
| `nonneg_asym` | 1784 | 602/900 / 604/900 / 578/900 | 449 | 0.22% / 99.78% | Ada 105/144 (72.92%) |
| `nonneg_cp` | 175 | 72/900 / 53/900 / 50/900 | 141 | 76.60% / 23.40% | Finn 19/138 (13.77%) |
| `true_transformer` | 1807 | 584/900 / 616/900 / 607/900 | 450 | 0.00% / 100.00% | Mia 104/142 (73.24%) |
| `semi_nonnegative` | 1805 | 612/900 / 575/900 / 618/900 | 450 | 0.00% / 100.00% | Jo 102/130 (78.46%) |

Distance counts token positions from the owner to their item in the facts. Different verbs accompany different distances. The two mistake percentages condition on missed scenes. The last column shows the largest of 20 observed name error rates, a descriptive comparison on one seed.

## Do answers follow the owner?

We cycle the three names in the facts while keeping the question, item positions and word counts fixed. The right answer changes for every prompt. The first column asks whether the original top three guesses recover exactly the three listed items. Percentages use 2,700 brief prompts. A scene passes both assignments only with all 12 answers correct.

| Model | All items in top three | Answer changes | Correct after cycle | Correct before and after | Scenes passing both |
|---|---:|---:|---:|---:|---:|
| `nonneg_asym` | 100.00% | 0.78% | 33.70% | 0.04% | 0/450 |
| `nonneg_cp` | 10.85% | 93.15% | 92.96% | 87.67% | 251/450 |
| `true_transformer` | 69.56% | 2.52% | 32.96% | 0.41% | 0/450 |
| `semi_nonnegative` | 83.30% | 1.41% | 33.04% | 0.19% | 0/450 |

This intervention is exploratory. The gate uses the original validation scenes.

[All counts and confusion matrices](errors_101.json) · [Replay code](../../phase0_binding_errors.py) · [Protocol](README.md)
