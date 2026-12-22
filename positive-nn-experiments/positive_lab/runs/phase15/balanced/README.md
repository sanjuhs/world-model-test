# Balanced speakers · A narrow success that breaks under rewording

**A learned copy mechanism solved 600 of 600 familiar-name groups and 594 of 600 with new answer names. Inserting “some” before the foods reduced both results to zero.** This is a synthetic check of whether the necessary information is available in the prefix. It does not qualify any general language model for more training.

## What a complete group requires

Start with “At lunch, Ada asked for apples. Ben wanted pears.” Ask who wanted apples and who wanted pears. Swap Ada and Ben in the passage, then ask both questions again. The model must generate the correct name, period and end marker on all four prompts. Always choosing the requester or always choosing the first person scores zero complete groups.

The [first comparison](PROTOCOL.md) uses a separate 1,272,000-target stream from scratch, with ordinary next-token loss. All 12,000 training groups include both roles and both orders. Forty unordered food combinations are held out. Familiar tests new food pairings with names previously generated as answers. New tests the same pairings and wording with 16 names that appeared in neutral prose only. Every name uses one token. This is one seed and one pass. Both models share the first two blocks exactly at initialization, including the small output projection scale used for eight layers.

| Model | Trainable weights in this step | Familiar answers /2,400 | Familiar groups /600 | New answers /2,400 | New groups /600 |
|---|---:|---:|---:|---:|---:|
| Two layers | 627,008 | 1,195 | 0 | 0 | 0 |
| Eight layers | 922,688 | 1,084 | 0 | 0 | 0 |
| Frozen eight layers with a copy head | 3,137 | 1,198 | 0 | 1,199 | 0 |
| Same setup with learned word matching | 3,241 | 2,400 | 600 | 2,394 | 594 |
| Matching weights zeroed at inference | 0 | 1,176 | 0 | 1,157 | 0 |

## Why the extra 104 weights matter

For the [follow-up](COPY_PROTOCOL.md) we froze the eight-layer model and gave two new output heads one additional pass through the same data. They mix vocabulary predictions with a learned distribution for copying visible tokens. Both heads can use the current state and earlier states. One also receives an explicit record of which recent tokens match earlier tokens. It learns how far to move from each match when choosing a word to copy. There are no answer lists or special name positions during generation.

The two largest coefficients were +11.26 and +11.18. Both look four tokens back from the answer boundary, at the food in the question. They favor copying a token three or two positions before a matching food in the story. Those distances correspond to “Ada asked for apples” and “Ben wanted pears”. The match signal gives the system a strong clue about how to solve this task. The experiment cannot explain why the ordinary signed models failed to learn the same rule.

## How well does it transfer?

These are exploratory wording changes on the same 600 groups per slice. Scores require all four answers correct. No model was updated for these checks.

| Text change | Familiar /600 | New /600 |
|---|---:|---:|
| Original | 600 | 594 |
| Both clauses use “wanted” | 597 | 586 |
| Both use “asked for” | 600 | 596 |
| Insert “some” before each food | 0 | 0 |
| Insert “fresh” before each food | 0 | 0 |
| Insert “the” before the foods in the story | 0 | 1 |
| Insert “the” before the food in the question only | 563 | 575 |
| Begin with “At the park,” | 50 | 97 |
| Begin with “One day,” | 74 | 43 |
| Begin with “At dinner,” | 79 | 115 |
| Begin with “At breakfast,” | 61 | 102 |

“Some”, “fresh”, “dinner” and “breakfast” introduce tokens absent from this tiny training stream. We therefore repeated the check using “the”, which occurs in the neutral training lines. Adding it in the story almost eliminates complete successes. Adding it in the question leaves most successes intact. The location of the edit matters.

“One day,” has the same token length as “At lunch,” and occurs 6,000 times in the neutral training sentences. The drop to 74 and 43 shows that changed distances alone cannot explain the failure. The surrounding text also affects the frozen states and the gate. The follow-ups with “the” and “At the park,” use only tokens seen in the synthetic stream. The compounds and contexts may still be new.

## Checks

An independent audit parsed the questions and reconstructed speaker labels, checked all 54,000 records and verified disjoint training and validation food combinations. A prefix-by-prefix replay checked 115,200 next-token decisions and 19,200 two-way preferences across the four eight-layer readouts. All decisions matched. An early float32 probability-sum check identified a rounding discrepancy of approximately 0.000025 in the base vocabulary softmax. Recomputing validation probabilities at higher precision resolved it. The replayed training produced bit-identical weights for both new heads.

[Two layers](depth_2.json) · [Eight layers](depth_8.json) · [Copy and ablation](copy.json) · [Wording stress test](wording.json) · [Balanced data](../../../phase15_balanced.py) · [Copy code](../../../phase15_pointer.py) · [Wording code](../../../phase15_wording.py) · [Independent checks](../../../test_phase15_pointer_audit.py)
