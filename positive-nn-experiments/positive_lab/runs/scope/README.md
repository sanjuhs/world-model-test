# Does a separate address for each word help retrieval?

**5 of five nonnegative sentence runs passed.** The median was 100.00% of complete scenes, compared with 100.00% when each address included the full preceding text. The median paired change was +0.00 percentage points. 0 of five seeds improved.

This model gives each word an address made from preceding words. It compares the final name with the addresses and uses the resulting attention to read the answer. Its projections and word preferences are learned. The address ranges are hand-designed. The sentence version explicitly uses periods. This task always puts the queried name at the end and gives each person one relevant object. No weights come from a language model.

## The primary test

A scene counts only if all three people get the right item in both orders. Training uses 99,900 mixed-length queries per seed. Evaluation has 450 scenes with a new noun pair and a question shorter than every training question. All words are familiar. The same prompts are used for each seed. Each row below counts whole scenes.

| Seed | Sentence | All earlier words | Difference in points | All 12 before and after owner exchange |
|---|---:|---:|---:|---:|
| 331 | 450 | 450 | +0.00 | 450 |
| 347 | 450 | 450 | +0.00 | 450 |
| 359 | 450 | 450 | +0.00 | 450 |
| 373 | 450 | 450 | +0.00 | 450 |
| 389 | 450 | 450 | +0.00 | 450 |

The predeclared repeatability criterion was met. The predeclared benefit over unrestricted addresses was missed.

## What breaks?

Medians over the same five seeds. Each condition has 450 scenes. Full and new ask about three people using familiar-length questions. Brief shortens the question. Four adds a person. The gap columns place the item six or seven words after its owner. The second gap-seven condition uses different verbs. Joined replaces a period with “and” while preserving word positions. Every column starting at Brief uses the same short question.

| Model | Parameters | Full | New | Brief | Four | Gap 6 | Gap 7 | Gap 7 alt | Joined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| positive_sentence | 9,052 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| positive_six | 9,052 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 100.00% |
| positive_all | 9,052 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 99.78% |
| signed_sentence | 9,052 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 92.44% |
| signed_six | 9,052 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 99.56% |
| signed_all | 9,052 | 98.44% | 98.44% | 98.44% | 82.22% | 98.67% | 98.44% | 98.44% | 92.22% |
| tied_B | 42,956 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| signed | 42,956 | 100.00% | 100.00% | 99.33% | 98.00% | 18.89% | 13.33% | 2.00% | 99.33% |

Positive and signed memories have identical sizes, norms and optimizer settings. The two bottom rows are independently trained two-layer decoders on the same examples. The decoder comparison changes several features at once. The memory supplies a strong cue about how to do the task, so direct comparisons of model size or training speed have limited scope.

## Swap the people, keep the question

Exchange only the first two names in the story. The queries stay fixed. Affected and unaffected both require the correct answer before and after the exchange. All 12 requires all six answers in each story. Individual is accuracy over the 2,700 original prompts. Other columns count complete original scenes at initialization, after removing query similarity or after removing learned word priority at inference. All entries are five-seed medians.

| Model | Individual | Affected / 1,800 | Unaffected / 900 | All 12 | Untrained | No query | No priority |
|---|---:|---:|---:|---:|---:|---:|---:|
| positive_sentence | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 51.11% |
| positive_six | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 57.11% |
| positive_all | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 75.11% |
| signed_sentence | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 100.00% |
| signed_six | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 94.00% |
| signed_all | 99.74% | 99.56% | 99.78% | 97.78% | 0.00% | 0.00% | 70.00% |
| tied_B | 33.33% | 0.33% | 23.11% | 0.00% | 0.00% | — | — |
| signed | 99.89% | 99.61% | 99.56% | 97.56% | 0.00% | — | — |

## First example in file order

The following examples use the first seed of the nonnegative sentence model. Predictions use the full vocabulary.

> Kai lifted the bell. Mia put away the book. Lina gently put away the hat. item handled by Kai

Expected **bell**. Predicted **bell**.

> Mia lifted the bell. Kai put away the book. Lina gently put away the hat. item handled by Kai

Expected **book**. Predicted **book**.

## Checks and limits

Forward checks found nonnegative floating tensor outputs on 40,500 short-query evaluations across the positive memory runs. This count repeats the same 2,700 prompts. Gradients and optimizer updates may have either sign. Total training time summed over the 40 one-thread runs was 3.1 minutes on the local CPU, excluding data preparation and scoring.

A hard boundary can simplify the search. A lexical matching strategy can solve this benchmark. A clean answer after an owner swap does not establish a dedicated owner neuron. These experiments do not test dialogue, long-form writing or belief tracking.

[Pre-run design](../../SCOPE.md) · [Data](../../SCOPE_DATA.md) · [Code](../../scope.py) · [All results and word preferences](summary.json)
