# Can a few explicit grammar lessons change the outcome?

This exploratory supervised follow-up was specified after examining the [frozen models](runs/agreement/README.md). Their subject–verb agreement was weak. We now use those 1,280 known prompts as teaching examples. The evaluation uses new subjects and places chosen from the pretraining vocabulary without access to model outputs. The lesson checkpoints stay separate. No primary score, language-model training file or earlier test result is changed.

## Matched lesson

Each of the six model families (signed, A, B, C, tied signed and tied B) has three pretrained eight-layer models and three freshly initialized eight-layer controls, with seeds 101, 202 and 303. Start with a new optimizer in every case. Train all weights on the next verb, the only scored position, using full 4,096-way cross-entropy. No shortlist in training. Each batch contains eight sets of four prompts. Each quartet varies the number of the subject and the number of an intervening noun independently.

Train four epochs at 40 batches per epoch. Shuffle quartets per epoch using a single NumPy generator seeded with 191227. Use the identical order for all 36 trials. Use AdamW, learning rate 0.001, betas 0.9 and 0.95, weight decay 0.01 and gradient clipping at one. Project after each step as in language training. Keep all eight blocks active. For A and C, update thresholds from every input position after the step. Evaluate only the last checkpoint. Freeze all outputs before scoring new examples.

## Test and decision

Use the full [new word grid](../curriculum/number_transfer.py). The old and new words come from the same tokenizer. The new subject and intervening nouns are disjoint from the teaching grid. Use four conditions formed by crossing known and new subjects with known and new phrases. The first condition measures recall of the lesson. The last is the main transfer condition. Word order and number of tokens never change. A classifier using just the first noun could succeed. Claims of grammatical generalization beyond this layout would require new tests.

The primary model is B with full pretraining. Require every seed to solve at least **50% of the new-subject, new-phrase quartets** and exceed the corresponding adapted random initialization on that measure by **at least 15 percentage points**. A complete quartet requires the correct verb to outrank its rival on all four prompts, with ties treated as errors. This practical threshold is a decision rule, not a significance test. Every other comparison is descriptive. Also score each pair, each individual choice and rank one across the vocabulary. Report the clean and adapted models and all seeds. Reuse the archived unedited scores for the initial teaching grid.

As a cost of specialization, score the adapted pretrained models on the same fourth-stage validation prose used in the original run. Compare with the archived prose cross-entropy. Even a transfer success should not count as a general language improvement. Report a warning if the mean increase exceeds 0.10 nats per prose token. Keep this validation check out of training and selection.

## Can a small readout recover number from new words?

Read the 64-dimensional continuous state at the subject itself, after “The” and the noun, at input and after each block. Causality makes the following suffix irrelevant here. These are residual features. They are not individual feedforward neurons. Fit two readouts using only the 40 known noun pairs in each model, both before and after the lesson. Apply to the disjoint new noun pairs. Score both forms correctly to count a pair. Include fresh random controls and a non-neural reference using log token frequencies by pretraining lesson.

- For one coordinate use the midpoint between the two class means. Orient the sign toward the singular mean. Select the coordinate by the highest complete-pair count on the teaching set, breaking ties by individual hits then lowest index.
- For all 64 values choose the closer Euclidean class centroid. Exact ties fail.

These readouts have access to labeled examples. They measure decodability from the subject and cannot establish that the model uses a feature when choosing its verb. Report every layer. Do not choose a layer on the held-out results.
