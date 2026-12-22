# Phase 1 review · Hold scaling

**Signed ReLU predicts prose best. Semi concentrates its MLP contributions into fewer units. All three models struggle to change their answers when the facts change.** Keep the 10M, width-64 checkpoints for diagnosis. Leave width expansion, context 256 and 30M–50M training on hold.

[Interactive report](index.html) · [All tables](README.md) · [Protocol recorded before scoring](../../PHASE1.md) · [Unfiltered samples](SAMPLES.md) · [Reproduction](REPRODUCE.md)

## What improved

Each model trained from scratch on the same 10,000,536 v2 targets over 7,002 updates. Each had 922,688 parameters, eight layers, four heads and context 128. Results use validation only. Columns with three counts follow seeds 101, 202 and 303.

| Model | Prose PPL | Overall PPL | Whole v2 families /306 | Both correct v2 /366 | Both correct v1 /139 |
|---|---:|---:|---:|---:|---:|
| Signed ReLU | 14.74 | 21.96 | 0, 1, 0 | 1, 2, 0 | 0, 0, 0 |
| Semi | 15.33 | 22.32 | 0, 0, 0 | 1, 1, 1 | 0, 0, 0 |
| GELU Transformer | 17.03 | 24.29 | 1, 0, 2 | 1, 0, 2 | 0, 0, 0 |

Perplexities are geometric means. With identical starting tensors, changing GELU to ReLU lowered prose perplexity by 13.48%. Semi beat GELU by 10.00%, yet its perplexity was 4.03% higher than signed ReLU. This ordering held in every seed. Semi minus signed ReLU averaged +0.03947 nats, with a 95% paired document interval of +0.03617 to +0.04268 over 740 documents. The interval holds all three trained seeds fixed.

The ReLU improvement is clear for this recipe. Semi changes both initialization and subsequent projection of its MLP output weights. Their separate effects remain unresolved. The conditional fourth arm required a consistent Semi win and was skipped.

## Where comprehension breaks

Take the first validation family in the [signed ReLU seed 101 predictions](qa_errors/v2_relu_signed_101.json). Yuri takes the ball and Nico takes the feather. In the second passage they swap. Asked which thing Yuri took, **all nine models ranked the feather first both times**. Seven also generated that exact response both times. The remaining two matched neither candidate exactly.

* **Some context helps.** On 636 questions, the nine runs gave 56–90 exact answers each with the passage and 0–6 with just the question. The old v1-trained Semi and Transformer gave only 6–13 exact answers on the same v2 questions. Training corpus, step counts and initial token biases all changed.
* **The edited fact rarely controls the answer.** Of 693 correct responses pooled across nine evaluations of the same prompts, 594 (85.7%) came from families where every variant elicited the same known answer. Each gives one correct response by construction. Exact matching includes punctuation and the end marker. Responses outside the candidates may include formatting errors. See the [error breakdown](qa_errors/README.md).
* **The problem survives candidate scoring.** In a follow-up [ranking check](qa_errors/MENTIONS.md), 2,610 of 2,754 family evaluations had an unchanged top candidate across every variant. For 200 pairs with both answer words present in the same order, the ranking switched correctly 38 times and in the wrong direction 37 times across the nine runs. Stable rankings can still hide changes in probabilities.

The scaling screen required both more complete v2 families and more both-correct v1 pairs in every seed relative to each returning model's earlier reference. Semi fell from 1, 3 and 2 correct v1 pairs to zero. Transformer fell from 2, 3 and 6 to zero. Signed ReLU has no matched earlier reference. Even within v2, every model solved at most two complete families per seed. These values give little support for scaling.

## What the independent experiments add

**Features.** The [whole-word audit](features/README.md) covered 3,909 word-document pairs in 735 of 740 prose documents. The 64 words were frozen from training prose. Layers 2–7 used 4.04 effective contributors for Semi, 8.67 for signed ReLU and 38.36 for GELU. Four-unit interventions propagated through all later blocks. After training-energy matching, Semi beat signed ReLU in two seeds on loss and one on category probability. Matching edit lengths [at each individual prefix](features/DOSE.md) shrank the mean effects to +0.00825, +0.00742 and +0.00295 nats respectively, with 8.9%, 15.5% and 21.4% of original energy retained. Semi has more concentrated contributions. A reliable advantage in selective control remains unproven.

**Strict language model.** At seed 101, [permanent Q/K sharing](strict/README.md) raised v1 prose perplexity from 32.35 to 38.78, raised overall perplexity from 70.26 to 75.21 and reduced L8 effective rank from 5.92 to 4.84. The isolated implementation preserves the historical loader, direct O and 0.04 V/O density. Sharing removes 32,768 weights. Low rank persists. Its cause remains open.

**Supervised retrieval.** At seed 101 and 3,122 updates, [permanent sharing](binding/README.md) passed with 437/450 scenes against a threshold of 361. Independent Q/K got 275. Equal initialization with independent updates got zero despite identical starting logits to the tied model. Semi got zero with and without the added 0.25 prompt loss. These separate models use a small supervised vocabulary. This result has yet to transfer to language modeling.

## One proposed experiment for review

Keep the architecture fixed. Compare two signed ReLU runs with exactly the same wave-one training families, batch order, optimizer steps and starting weights. Keep ordinary next-token loss in both. In one arm add a loss that rewards ranking the correct answer above the other answers from the same training family after each edit. Fix its coefficient before scoring and record the extra candidate-scoring compute separately. Use only train-split alternatives. Reuse the existing control checkpoint only if the full training stream and optimizer setup match.

Check exact family generation, changed-answer pairs on both corpora, candidate reversals and prose loss together. A gain only in candidate choice would leave the free-generation gate closed. Replicate a promising seed across the other two before considering scale. Keep position changes, Semi Q/K tying and new residual designs separate. No follow-up has been launched.

The [legacy cleanup](LEGACY_CLEANUP.md) preserved saved 30M checkpoints and width results. This review package excludes weights, raw corpora and process records. Some historical links require the original workspace.
