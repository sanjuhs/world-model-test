# Phase 1 · What transfers to the new corpus?

Decision rules recorded before evaluation of the new checkpoints. This phase is restricted to width 64, eight layers, four heads, 128 positions. All comparisons use validation only. Width changes, 256 context, 30M–50M training, positional hybrids and new residual designs are deferred. There is no automatic scale-up.

## Three matched language models

Train from scratch on 10,000,536 v2 wave-one targets per fit, with seeds 101, 202 and 303 paired across all three arms. Every fit receives exactly the same length-bucketed, shuffled 7,002 minibatches at batch size 24, with the same AdamW schedule as Phase 0 adjusted for step count. The shared tokenizer has 4,096 entries. All log-count biases use only v2 wave-one training frequencies. There is no label smoothing in the main comparison.

* Transformer uses Gaussian MLP weights and GELU.
* Signed ReLU starts from the exact same tensors as Transformer and replaces GELU with ReLU.
* Semi uses ReLU and projects the MLP output weights to nonnegative values at initialization and after each update. All its other initial tensors match the two controls exactly.

Primary comparison is full v2 validation prose cross-entropy, pooled by token across stories, dialogue and creative writing. Also report overall loss, every source, accuracy, layer-eight rank, deep attention replacement cost using fixed training means, and paired seed differences. A relative perplexity is exp(mean paired CE difference). The models share one corpus order. A paired document bootstrap over the 740 validation documents, with each document's losses averaged across seeds, describes sensitivity to which documents were scored. It does not estimate uncertainty over training seeds.

Only if Semi beats signed ReLU on prose in all three paired seeds and the upper bound of a central 95% paired document bootstrap interval for Semi minus ReLU is below zero, run one initialization control at seed 101. This control starts with Semi's tensors, then permits negative output weights. It is separate from the three main arms.

## Comprehension and passage changes

Count every v2 social and comprehension question (636 in 306 families). Success requires exact greedy generation through the end token on every variant of a family. Separately report all-pairs generation when the passage changes the correct answer, choice among candidate answers, and question-only controls. Retain the original v1 evaluation on 2,909 matched questions and 139 pairs with different correct answers and equal prefix lengths. The latter measures transfer to the old distribution. Report both the matched accuracy change and the log probability change.

The user asked for real movement on both exact families and passage swaps before scaling. As a conservative screen, require gains in both exact v2 families and both-correct v1 pairs in every seed against that model's v1-trained Phase 0.5 reference. Report v2 changed-answer pairs directly as well. Signed ReLU has no v1-trained reference in this project. Use it to identify activation effects, without inventing an earlier baseline. Passing the screen warrants review of absolute rates and replication before any larger run. No perplexity or feature result can substitute for answering changed questions.

## Independent probes

The feature audit keeps the old v1 L8 measurement. The new 64-word lexicon was selected from v2 wave-one training prose only, then frozen before validation. Interventions measure effects on exact word loss and category probability after propagating through the remaining layers. Report raw removal and training-energy-matched controls separately. Vocabulary alignment is descriptive.

The strict seed-101 language comparison changes only Q/K sharing from the 3% smoothed, learned log-bias asymmetric recipe on v1. The separate binding task uses the original two-pass 3,122-step budget, frozen validation frames and 361-of-450 threshold. Identical initialization with two independent tensors tests initialization against permanent sharing. The Semi binding probe adds 0.25 times mean prompt next-token loss to the unmodified mean answer loss. It keeps RoPE fixed. Both experiments are single-seed diagnostics.
