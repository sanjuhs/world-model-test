# Phase 1.5 language comparison

**Neither intervention qualifies for replication.** Width and training budget remain fixed.

Signed ReLU, seed 101, 10,000,536 ordinary training targets, 7,002 matched updates. All three runs started with the same weights. The ordinary-loss checkpoint reproduced every archived Phase 1 score, document loss, QA decision and continuation exactly. Validation only.

Answer weighting counts each answer token ten times, including punctuation and the end marker. Contrastive training adds a ranking loss over answers to related training passages. It ran 35,306 extra distractor sequences covering 1,904,716 additional input positions. The other arms use no distractor passes. All results below use ordinary unweighted scoring.

The [screen](../../PHASE15.md) requires at least 4 whole v2 families, 4 both-correct v1 pairs and prose perplexity no higher than the control (14.713653812432, compared at full precision). A hit requires unrestricted greedy generation of the entire correct answer through punctuation and the end token. Every version of a family must pass.

| Arm | Prose PPL | Overall PPL | v2 exact /636 | Families /306 | v2 pairs /366 | v1 pairs /139 | Screen |
|---|---:|---:|---:|---:|---:|---:|---|
| [Ordinary loss](scores/baseline.json) | 14.7137 | 21.7337 | 77 | 0 | 1 | 0 | Reference |
| [Answer weighting](scores/answer.json) | 15.0122 | 21.8681 | 149 | 3 | 4 | 0 | Missed v2 families, v1 pairs, prose |
| [Contrastive loss](scores/contrast.json) | 14.8171 | 22.4394 | 9 | 0 | 0 | 0 | Missed v2 families, v1 pairs, prose |

Each v1 pair holds the question fixed and changes the correct answer at equal prompt length. The v2 set contains 294 two-way families and 12 four-way families. Each four-way family contributes six pairs. Pairs can share prompts.

## Paired prose and exact changes

The cross-entropy change is intervention minus control in nats per token. The central 95% interval resamples the same 740 prose documents 10,000 times, keeping the trained weights fixed. Negative values favor the intervention. The final two columns give central 95% empirical resampling intervals in hit counts. Shared templates and overlapping pairs make them descriptive.

| Arm | Prose ΔCE | 95% interval | PPL change | v2 pairs gained / lost | Families | v1 pairs |
|---|---:|---|---:|---:|---:|---:|
| Answer weighting | +0.02009 | [+0.01472, +0.02532] | +2.03% | 3 / 0 | [0, 7] | [0, 0] |
| Contrastive loss | +0.00701 | [+0.00175, +0.01232] | +0.70% | 0 / 1 | [0, 0] | [0, 0] |

## Does the answer follow the passage?

Choice ranks complete candidate answers by summed log probability including the end token. The model receives no candidate list. Correct and reversed require opposite choices in the two directions. An unchanged choice picks the same answer after the passage edit. The question-only control sees one prompt per family. It can earn at most one hit per family.

| Arm | Choice /636 | Whole choice /306 | Choice pairs /366 | Two-way correct | Reversed | Unchanged | Tied | Question-only exact /636 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary loss | 317 | 18 | 20 | 18 | 9 | 267 | 0 | 1 |
| Answer weighting | 301 | 4 | 5 | 4 | 9 | 281 | 0 | 9 |
| Contrastive loss | 299 | 1 | 2 | 1 | 9 | 284 | 0 | 5 |

The four directional counts cover the 294 two-way families. The linked scores include every pair, raw margins, family answers, predictions and question-only outcomes.

### When candidate words stay in the same order

In the same 200 families as the Phase 1 mention audit, each answer word occurs once in each passage, with unchanged relative order. First and last count a fixed preference for the earlier or later mention across both passages. A correct switch tracks the edit.

| Arm | First | Last | Correct switch | Reversed switch | Other | Both generated |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary loss | 78 | 108 | 7 | 7 | 0 | 0 |
| Answer weighting | 86 | 107 | 1 | 6 | 0 | 0 |
| Contrastive loss | 107 | 91 | 1 | 1 | 0 | 0 |

### Greedy repetition and source checks

Complete repeats count a single identical generated sequence through the end token on every passage of a family. Known repeats require that sequence to be one of the candidates. The independent generation check stops after 16 new tokens. Capped outputs cannot qualify as complete repeats. Every candidate fits within this limit.

| Arm | Repeated /306 | Known repeats | Capped /636 | Wrong candidate | Outside candidates | v1 matched / shuffled exact |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary loss | 236 | 68 | 3 | 104 | 455 | 27 / 16 of 2909 |
| Answer weighting | 250 | 131 | 1 | 163 | 324 | 80 / 26 of 2909 |
| Contrastive loss | 260 | 9 | 0 | 10 | 617 | 0 / 0 of 2909 |

| Arm | Source | Exact | Whole families | Both exact | Whole choice | Question-only exact |
|---|---|---:|---:|---:|---:|---:|
| Ordinary loss | comprehension | 39/306 | 0/153 | 0/153 | 3/153 | 0/306 |
| Ordinary loss | social | 38/330 | 0/153 | 1/213 | 15/153 | 1/330 |
| Answer weighting | comprehension | 66/306 | 0/153 | 0/153 | 0/153 | 0/306 |
| Answer weighting | social | 83/330 | 3/153 | 4/213 | 4/153 | 9/330 |
| Contrastive loss | comprehension | 4/306 | 0/153 | 0/153 | 1/153 | 4/306 |
| Contrastive loss | social | 5/330 | 0/153 | 0/213 | 0/153 | 1/330 |

## Validation perplexity by source

| Source | Tokens | Ordinary loss | Answer weighting | Contrastive loss |
|---|---:|---:|---:|---:|
| stories | 60,955 | 15.939 | 16.285 | 16.061 |
| dialogue | 60,952 | 13.005 | 13.243 | 13.132 |
| creative | 15,166 | 17.519 | 17.918 | 17.407 |
| grounded | 18,547 | 147.507 | 142.278 | 130.189 |
| math | 18,362 | 446.327 | 372.256 | 399.962 |
| comprehension | 20,185 | 21.565 | 22.823 | 24.324 |
| social | 24,502 | 4.726 | 5.015 | 6.532 |

## Unfiltered greedy continuations

The four Phase 1 prompts are unchanged. Each continuation stops at the end token or 48 generated tokens. The repetition fraction counts repeated three-token sequences after their first occurrence, within each continuation, excluding the end marker. These samples do not affect the screen.

### Ordinary loss

21 of 158 generated trigrams repeated.

**Once upon a time**

~~~text
, there was a little girl named Lily. She had a big, red ball. She loved to play with her ball. One day, she found a big ball. She wanted to play with it. Lily went to the park with her
~~~

**Betty hid the sugar in a box. Her brother looked under the bed. Then he**

~~~text
 saw a big box. He wanted to see what was inside. He tried to open the box, but it was too late. He tried to get the box, but it was too late. He tried to get the box. He tried
~~~

**"Where is my ball?" asked Tom.**

~~~text
 He said, "I will have muffins." "I like cookies," Tom said.
Q: Who asked for peas?
A: Tom.
~~~

**The red dog ran into the kitchen.**

~~~text
 The red goes were put. The spoon was in the basket. The dog was happy. The dog wagged its tail.
Q: What was in the dog?
A: The spoon.
~~~

### Answer weighting

22 of 163 generated trigrams repeated.

**Once upon a time**

~~~text
, there was a little girl named Lily. She loved to play with her friends. One day, she went to the park to play. Lily saw a big tree with a big tree. She wanted to play with it. Lily asked her
~~~

**Betty hid the sugar in a box. Her brother looked under the bed. Then he**

~~~text
 saw a big box. He wanted to play with it. He ran to the box and found a big box. He picked it up and started to play with it. He was very happy. He put the box in his box. He
~~~

**"Where is my ball?" asked Tom.**

~~~text
 A bell rang in the distance. The sun came out, my ball is a long. Tom ran past the window. A little dog ran past the window. Tom ran away.
~~~

**The red dog ran into the kitchen.**

~~~text
 Look inside the room. The sun came out from behind a cloud. The sun came out from behind a cloud.
Q: Where was the cloud?
A: The basket.
~~~

### Contrastive loss

9 of 172 generated trigrams repeated.

**Once upon a time**

~~~text
, there was a little girl named Lily. She had a big, soft, soft bed. Lily loved to play with her toys and play with her toys. One day, Lily went to the park with her mom. She saw a big
~~~

**Betty hid the sugar in a box. Her brother looked under the bed. Then he**

~~~text
 saw a big box. He wanted to play with it. He ran to the box and saw a big dog. The dog was sad. The dog said, "Hi, cat! I am a dog. I am a dog. I
~~~

**"Where is my ball?" asked Tom.**

~~~text
 Who is Mia, and Mia. Then it is? It is a long. Mia wants Mia to play a picture. Miaves the ball to Lily. She says, "I like to play with the ball." The sun hat is the
~~~

**The red dog ran into the kitchen.**

~~~text
 The room was tidy. The room was in the room. The sun came out from behind a cloud.
Q: What did the cupboard hold?
A: The leaf.
~~~

[All comparisons and exact hit IDs](language.json) · [Evaluation](../../phase15_score.py) · [Decision rules](../../phase15_score_report.py)
