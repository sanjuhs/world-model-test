# Does the verb follow the subject?

**The fully nonnegative B language model missed the target.** 0/3 runs got both verbs right on at least half of the 640 pairs and had a positive mean contrast for every suffix. A pair only counts if the model prefers “is” for one subject and “are” for several. It gets no credit for choosing a single verb twice.

> The bird by the trees …
>
> The birds by the trees …

The 1,280 prefixes cross 40 noun pairs with 16 suffixes. The words were familiar. None of the complete prefixes appeared as a normalized phrase in the training records. Changing the subject leaves the last three tokens unchanged. The final noun agrees with the subject in half the prompts and conflicts in the others. Each row averages three runs of an eight-layer language model. The separate word memory plays no role.

## Can the model choose the right verb?

Bare pairs end right after the subject. Full pairs end after the intervening phrase. Random is the same full test on untrained models. Match and conflict count individual choices with the final noun agreeing or disagreeing with the subject. The last column requires all four combinations of subject and location to be right.

| Model | Bare pairs | Full pairs | Random | Match | Conflict | All four |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | 3.33% | 7.19% | 0.00% | 70.83% | 30.99% | 0.83% |
| A | 14.17% | 1.04% | 0.00% | 56.51% | 40.47% | 0.00% |
| B | 6.67% | 1.51% | 0.00% | 61.93% | 35.68% | 0.21% |
| C | 3.33% | 5.62% | 0.00% | 55.62% | 47.97% | 1.04% |
| tied_signed | 5.83% | 7.29% | 0.26% | 60.42% | 42.50% | 0.94% |
| tied_B | 1.67% | 5.83% | 0.00% | 52.92% | 51.67% | 0.21% |

## Sensitivity and confidence

Margin is the logit of “is” minus that of “are”. Contrast is the change in this margin when the subject goes from plural to singular. Positive contrasts indicate a shift in the expected direction, even if the model never changes its preferred word. Mass is the combined probability of the two verbs. Rank one counts prompts where the intended verb has the highest logit in the whole vocabulary. Many other words could also follow the prefix.

| Model | Seed | Correct pairs | Individual | Positive contrast | Contrast (nats) | Worst suffix (nats) | Mass | Rank one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | 101 | 62/640 | 54.14% | 70.00% | +0.9017 | -0.0304 | 1.27% | 0.70% |
| signed | 202 | 33/640 | 49.06% | 43.91% | -0.1219 | -0.6682 | 17.95% | 10.16% |
| signed | 303 | 43/640 | 49.53% | 47.34% | -0.0544 | -0.7655 | 0.34% | 0.00% |
| A | 101 | 9/640 | 47.73% | 27.66% | -0.1874 | -0.4950 | 0.03% | 0.00% |
| A | 202 | 11/640 | 47.89% | 52.50% | +0.0272 | -0.2459 | 0.10% | 0.00% |
| A | 303 | 0/640 | 49.84% | 47.81% | -0.0901 | -0.4291 | 0.47% | 0.00% |
| B | 101 | 11/640 | 46.17% | 13.28% | -1.1624 | -2.7815 | 0.17% | 0.00% |
| B | 202 | 17/640 | 50.23% | 53.91% | +0.0146 | -0.2018 | 0.01% | 0.00% |
| B | 303 | 1/640 | 50.00% | 38.28% | -0.3598 | -1.2084 | 0.11% | 0.08% |
| C | 101 | 96/640 | 55.08% | 74.53% | +1.2200 | +0.3480 | 0.44% | 0.16% |
| C | 202 | 5/640 | 50.39% | 82.81% | +0.8686 | +0.0885 | 2.05% | 0.16% |
| C | 303 | 7/640 | 49.92% | 75.78% | +0.9163 | -0.0197 | 9.81% | 12.19% |
| tied_signed | 101 | 30/640 | 51.88% | 65.00% | +0.8810 | -0.3148 | 28.06% | 15.86% |
| tied_signed | 202 | 45/640 | 51.33% | 60.78% | +0.7100 | -0.0910 | 14.16% | 8.75% |
| tied_signed | 303 | 65/640 | 51.17% | 55.16% | +0.2804 | -1.3810 | 0.13% | 0.08% |
| tied_B | 101 | 40/640 | 51.95% | 54.22% | +0.2852 | -0.4863 | 19.23% | 8.12% |
| tied_B | 202 | 11/640 | 50.78% | 66.88% | +0.9063 | -0.3445 | 4.61% | 1.41% |
| tied_B | 303 | 61/640 | 54.14% | 67.66% | +0.7549 | -0.0614 | 2.44% | 1.56% |

## Which hidden states still affect the verb?

Exchange the hidden states at just the subject position between the two prompts. Then run the remaining layers. The entries below are half the reduction in the original contrast, averaged over all pairs and seeds, in nats. If the subject swap fully reverses the contrast, this equals the original contrast. Positive values indicate an effect in the expected direction. Later positions can already carry information about the subject, and contributions can cancel.

Column zero means the embedding boundary, where the intervention amounts to changing the input. The last boundary comes after layer eight. At that point the model only reads the final position, so a subject swap has no effect. Both endpoints serve as implementation checks.

| Model | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| signed | +0.2418 | -0.1480 | -0.1917 | -0.1854 | -0.0865 | -0.0571 | -0.0803 | -0.0316 | +0.0000 |
| A | -0.0835 | -0.0191 | -0.0112 | +0.0039 | -0.0034 | -0.0157 | -0.0166 | -0.0091 | +0.0000 |
| B | -0.5025 | -0.0490 | -0.0425 | -0.0477 | -0.0487 | -0.0199 | -0.0030 | +0.0024 | +0.0000 |
| C | +1.0017 | +0.2138 | +0.1663 | +0.1531 | +0.1430 | +0.1086 | +0.0938 | +0.0251 | +0.0000 |
| tied_signed | +0.6238 | +0.3657 | +0.3151 | +0.1590 | +0.1631 | +0.1486 | +0.1454 | +0.1055 | +0.0000 |
| tied_B | +0.6488 | +0.0911 | +0.1705 | +0.1241 | +0.0947 | +0.0623 | +0.0573 | +0.0542 | +0.0000 |

### Checking the size of the edit

At the midpoint, compare changing number with replacing the subject by a different word of the same number. Both edits change one position. Their vector distances can differ. The first two columns give the average absolute change in verb margin. The other columns track signed effects. The subject and remaining positions add to the original contrast. The interaction measures how much the two directions of the subject edit differ.

| Model | Change number | Change noun | Subject | Other positions | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| signed | 0.3781 | 0.3476 | -0.0865 | 0.3283 | -0.0217 |
| A | 0.0593 | 0.0576 | -0.0034 | -0.0800 | -0.0015 |
| B | 0.0906 | 0.0757 | -0.0487 | -0.4539 | -0.0046 |
| C | 0.1722 | 0.1261 | 0.1430 | 0.8586 | 0.0039 |
| tied_signed | 0.3883 | 0.3204 | 0.1631 | 0.4607 | 0.0086 |
| tied_B | 0.1614 | 0.1672 | 0.0947 | 0.5541 | 0.0191 |

## Scope and checks

These are newly constructed English phrases with a fixed word order. A first-noun rule could solve all of them. Verbs may have low probability. A change to the margin alone cannot show general grammar or identify a concept neuron. Repeated nouns and frames make examples dependent. The random controls start at eight layers with default thresholds, so they give an initialization reference only.

Each run checked frozen parameters, unchanged states before the noun, bare-prefix equivalence and replay without edits. Both endpoint identities passed. Array axes for the clean logits are noun, suffix, number, field. For intervention logits, prepend boundary and edit type. Bare logits omit the suffix. Field labels, cohort order, prompt IDs and source hashes accompany the raw arrays.

[Plan](../../AGREEMENT.md) · [Data and counts](../../AGREEMENT_DATA.md) · [Generator](../../../curriculum/agreement.py) · [Inference](../../agreement_eval.py) · [Scoring](../../agreement_report.py) · [All results](summary.json) · [Index](index.json) · [Raw logits](raw.npz)
