# Can related nouns be recognized in a different sentence?

An external classifier sees seven examples of each category. It must assign a different noun to one of eight categories in two new sentence frames. A word such as **apple** is familiar to the language model and excluded from the examples used to classify it. The classifier sees hidden states. It never asks the language model to print a category.

## Final period, after all four lessons

The four tokens after the noun are always “in the picture.” The main score reads the last period at layer eight. Each run scores 64 nouns. All four models see the same words and prompts. Seeds are 101, 202 and 303. The other columns show the untrained reference, a sensitivity check allowing adjustment to the new sentence frames, and a seven-class check excluding musical instruments.

| Model | Seed 101 | Seed 202 | Seed 303 | Mean | Untrained | Adjusted | Without music |
|---|---:|---:|---:|---:|---:|---:|---:|
| signed | 14.1% | 15.6% | 12.5% | 14.1% | 12.0% | 28.1% | 14.9% |
| A | 12.5% | 12.5% | 12.5% | 12.5% | 13.5% | 16.7% | 15.5% |
| B | 12.5% | 12.5% | 21.9% | 15.6% | 13.5% | 26.6% | 17.9% |
| C | 17.2% | 12.5% | 12.5% | 14.1% | 12.0% | 19.8% | 15.5% |

Chance is 12.5% with eight categories and 14.3% with seven. Total training frequency gives 10.9%. Four counts, one per lesson, give **29.7%**, or 26.8% after removing music. A single frequent phrase, “a musical instrument”, recurs across all eight music words.

## Same words across stages

These columns use the final layer at each training stage. Both training exposure and network depth change. The count control uses only the lessons completed so far.

| Readout | 2 layers | 4 layers | 6 layers | 8 layers |
|---|---:|---:|---:|---:|
| signed · noun | 21.9% | 29.7% | 33.9% | 33.3% |
| signed · period | 16.1% | 12.0% | 16.1% | 14.1% |
| A · noun | 29.7% | 30.2% | 32.8% | 19.3% |
| A · period | 13.5% | 13.0% | 13.5% | 12.5% |
| B · noun | 29.2% | 27.6% | 22.9% | 16.7% |
| B · period | 11.5% | 12.5% | 13.0% | 15.6% |
| C · noun | 28.1% | 33.9% | 31.8% | 20.8% |
| C · period | 15.6% | 13.5% | 13.5% | 14.1% |
| Counts by lesson | 13.0% | 23.4% | 31.2% | 29.7% |

## Inside the final network

Every column now uses the same checkpoint. Zero denotes the input embedding. A common period before any layer contains no information about the preceding noun.

| State | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| signed · noun | 63.5% | 51.0% | 51.6% | 46.4% | 42.7% | 42.2% | 38.5% | 38.5% | 33.3% |
| signed · period | 12.5% | 12.5% | 12.5% | 13.0% | 14.1% | 12.5% | 13.5% | 14.1% | 14.1% |
| A · noun | 36.5% | 38.5% | 37.0% | 26.0% | 26.0% | 27.6% | 26.0% | 20.8% | 19.3% |
| A · period | 12.5% | 13.0% | 13.0% | 12.5% | 11.5% | 12.5% | 12.5% | 12.5% | 12.5% |
| B · noun | 38.5% | 38.0% | 33.3% | 30.2% | 27.1% | 27.1% | 26.0% | 18.2% | 16.7% |
| B · period | 12.5% | 15.1% | 14.6% | 15.1% | 13.5% | 14.6% | 14.1% | 14.6% | 15.6% |
| C · noun | 30.7% | 27.6% | 31.2% | 30.7% | 29.2% | 25.0% | 24.0% | 20.8% | 20.8% |
| C · period | 12.5% | 15.1% | 16.1% | 16.1% | 14.6% | 14.6% | 12.5% | 16.1% | 14.1% |

## Which categories drive the result?

Mean fraction correct at the final period. Each category contains eight nouns.

| Model | Food | Music | Vehicles | Worn | School | Play | Tableware | Furnishings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| signed | 0.0% | 20.8% | 12.5% | 0.0% | 33.3% | 45.8% | 0.0% | 0.0% |
| A | 33.3% | 0.0% | 4.2% | 8.3% | 0.0% | 16.7% | 25.0% | 12.5% |
| B | 33.3% | 0.0% | 58.3% | 0.0% | 4.2% | 8.3% | 16.7% | 4.2% |
| C | 0.0% | 4.2% | 12.5% | 4.2% | 0.0% | 45.8% | 0.0% | 45.8% |
| Counts by lesson | 62.5% | 50.0% | 0.0% | 12.5% | 62.5% | 0.0% | 50.0% | 0.0% |

The vocabulary is small and the groups are hand-selected. Frequency, familiar phrases and word ambiguity can all affect these numbers. A decoder outside the network can recover a signal that the model itself never uses. The test cannot isolate concept neurons or establish causal reasoning.

[Fixed protocol and word list](../../NOUN_PROBE.md) · [Every noun, layer, seed and hash](results.json) · [Source](../../noun_probe.py)

Each prediction is the index of the highest score in the displayed class order, starting at zero. Ties store the first index for reference and receive fractional credit. The seven-class control omits music from both the class list and the flattened, class-ordered word list.
