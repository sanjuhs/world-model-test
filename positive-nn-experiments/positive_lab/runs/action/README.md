# Is the verb part of the lookup?

All 40 trained models are frozen. Each scene has four items. The control gives four people one item each. The challenge gives two people two items each, one held and one lifted. Answering all eight questions requires matching both the person and action in both story orders.

Each rate is the median of five seeds. Individual accuracy uses 3,600 questions. Whole-scene accuracy uses 450 scenes. Switch and Both use the 1,800 pairs of challenge prompts that differ only in the question verb. A verb-blind model cannot exceed 50% individual accuracy or solve a whole challenge scene.

| Model | Control individual | Control scenes | Challenge individual | Challenge scenes | Switch | Both correct |
|---|---:|---:|---:|---:|---:|---:|
| positive_sentence | 100.00% | 100.00% | 50.00% | 0.00% | 0.00% | 0.00% |
| positive_six | 100.00% | 100.00% | 50.00% | 0.00% | 0.00% | 0.00% |
| positive_all | 100.00% | 100.00% | 50.00% | 0.00% | 0.00% | 0.00% |
| signed_sentence | 100.00% | 100.00% | 50.00% | 0.00% | 0.00% | 0.00% |
| signed_six | 100.00% | 100.00% | 50.00% | 0.00% | 0.11% | 0.06% |
| signed_all | 97.61% | 82.67% | 50.00% | 0.00% | 0.00% | 0.00% |
| tied_B | 25.03% | 0.00% | 25.25% | 0.00% | 0.28% | 0.00% |
| signed | 99.81% | 98.44% | 49.92% | 0.00% | 0.06% | 0.00% |

For the nonnegative sentence memory, complete challenge scenes out of 450 in seed order were 0, 0, 0, 0, 0.

## First scene in file order

> Rose lifted the grape. Pia lifted the fig. Rose held the ball. Pia held the toy.

| Question | Correct answer | Nonnegative sentence model, seed 331 |
|---|---|---|
| item held by Pia | toy | fig |
| item lifted by Pia | fig | fig |
| item held by Rose | ball | ball |
| item lifted by Rose | grape | ball |

There were 450 distinct ordered challenge stories. The test reuses the four-object sets from the earlier benchmark. Training had one object per person, two or three people and no action-specific question. This test asks how well that learned rule transfers without any further instruction. A failure here cannot settle whether action training would help.

[Pre-scoring plan](../../ACTION.md) · [Code](../../action.py) · [All seeds](results.json)
