# Which item wins when attention moves?

**Tied B chose the other item 99.84% of the time after an item-weight swap.** Moving the same amount of attention from the same source to a word before either item produced 26.80% other-item predictions. Neither intervention used an answer key or another prompt. This isolates the importance of the destination in the final attention step.

We froze [ten checkpoints](../tied_primary/README.md) from the fixed 14-token task. Each model sees the same 2,000 test prompts grouped into 1,000 owner swaps across 25 noun pairs. Rates average five seeds per architecture. All predictions use the full 50-word vocabulary. A reversed pair requires two initially correct answers to become two distractor predictions. All pairs count in the denominator.

## Matched attention changes

At the final query in block two, **swap** exchanges each head’s weights for noun positions 3 and 8. **Divert** removes the same amount from the higher-weighted noun and adds it to the first “the” at position 2. That position can encode the first owner but cannot see either noun. The model keeps all value vectors and earlier states fixed. We recompute the attention output and everything downstream.

| Model | Operation | Correct | Distractor | Other word | Reversed pairs | Mass moved | Value change |
|---|---|---:|---:|---:|---:|---:|---:|
| tied_B | Clean | 99.93% | 0.07% | 0.00% | 0.00% | 0.0000 | – |
| tied_B | Swap | 0.16% | 99.84% | 0.00% | 99.60% | 1.8866 | 7.900 |
| tied_B | Divert | 28.63% | 26.80% | 44.57% | 1.00% | 1.8866 | 7.092 |
| tied_B | Donor | 0.10% | 99.90% | 0.00% | 99.80% | 1.8859 | 7.893 |
| tied_B | Donor amount diverted | 27.83% | 27.34% | 44.83% | 0.88% | 1.8859 | 7.095 |
| tied_B | Same slot | 99.90% | 0.10% | 0.00% | 0.00% | 0.0797 | – |
| tied_signed | Clean | 99.99% | 0.01% | 0.00% | 0.00% | 0.0000 | – |
| tied_signed | Swap | 0.00% | 100.00% | 0.00% | 99.98% | 1.9095 | 8.609 |
| tied_signed | Divert | 5.24% | 5.24% | 89.52% | 0.02% | 1.9095 | 8.780 |
| tied_signed | Donor | 0.02% | 99.98% | 0.00% | 99.96% | 1.9093 | 8.605 |
| tied_signed | Donor amount diverted | 5.19% | 5.23% | 89.58% | 0.00% | 1.9093 | 8.778 |
| tied_signed | Same slot | 99.99% | 0.01% | 0.00% | 0.00% | 0.0565 | – |

Mass moved is half the absolute weight change summed across positions and both heads, with maximum 2. We also matched Euclidean distance per head and prompt. The largest mismatch in either measure was 6.3e-08. Diversion reduces total attention to nouns. Different recipients also give different changes to the concatenated value vector, shown as mean Euclidean distance before output projection. The operation moves a matched amount of attention while leaving these effects free to differ.

The [original donor protocol](../mechanism/README.md) copies the relative noun weights from the paired owner-swapped prompt. The donor carries information about the opposite answer. Its diversion control uses only the size of the transfer, which could still carry information. Same slot uses a different queried owner with unchanged noun order and answer slot. The direct swap and diversion above avoid these donor dependencies.

## Four units per noun

Validation prompts select the four of 240 final feedforward units with the largest standardized mean activation difference when a noun is the answer versus the distractor. We silence each set after activation at the query. Each test prompt receives the answer mask, the distractor mask and every one of the 23 unrelated masks. Positive margin drop means the answer lost ground relative to the distractor in logits.

| Model | Answer drop | Distractor drop | Unrelated drop | Clean accuracy | Answer mask accuracy |
|---|---:|---:|---:|---:|---:|
| tied_B | 0.4545 | -0.2692 | -0.0006 | 99.93% | 99.84% |
| tied_signed | 0.2148 | -0.0745 | 0.0077 | 99.99% | 99.98% |

The masks change score margins while leaving most predictions correct. Both architectures show strong attention steering. This evidence concerns item selection in a single template. It leaves open how the model originally finds the owner and whether any individual unit is necessary.

## Every seed

Swap, divert and donor columns give distractor rates. The last column subtracts unrelated-mask margin drop from answer-mask drop.

| Model | Seed | Swap | Divert | Donor | Margin difference |
|---|---:|---:|---:|---:|---:|
| tied_B | 17 | 99.85% | 14.40% | 99.95% | 0.415 |
| tied_B | 29 | 99.50% | 40.50% | 99.70% | 0.445 |
| tied_B | 41 | 99.90% | 35.70% | 99.85% | 0.517 |
| tied_B | 53 | 100.00% | 9.45% | 100.00% | 0.426 |
| tied_B | 67 | 99.95% | 33.95% | 100.00% | 0.471 |
| tied_signed | 17 | 100.00% | 4.25% | 100.00% | 0.188 |
| tied_signed | 29 | 100.00% | 5.45% | 99.95% | 0.209 |
| tied_signed | 41 | 100.00% | 5.05% | 100.00% | 0.203 |
| tied_signed | 53 | 100.00% | 5.05% | 99.95% | 0.219 |
| tied_signed | 67 | 100.00% | 6.40% | 100.00% | 0.216 |

Clean and masked replay checks gave a maximum absolute logit error of 0. The JSON also contains the two single-head interventions, head selection on validation, noun-specific effects and source hashes.

Run from the project root with `.venv/bin/python -B -m positive_lab.tied_mechanism`.

[Script](../../tied_mechanism.py) · [Raw results](results.json)
