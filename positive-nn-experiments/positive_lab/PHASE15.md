# Phase 1.5 · Does changing supervision help models follow edited facts?

Recorded before training. Start with signed ReLU at seed 101. Match the archived Phase 1 initialization, shuffled and padded batches, all 7,002 AdamW updates, learning rates, clipping and 10,000,536 v2 wave-one prediction targets. Keep width 64, 8 layers, 4 heads, RoPE and a 128-token window. Use the existing ordinary-loss checkpoint as the paired control after matching its record. Validation only. No larger training run or strict LM run.

## Two interventions

Write N for the nonignored target count in the current minibatch. Both start with the sum of all ordinary next-token cross-entropies divided by N. Keep the original denominator so that the coefficient on ordinary tokens stays fixed.

* **answer** adds 9 times the summed answer-suffix loss divided by N. The result gives each suffix token weight 10. Include all tokens after the prompt ending in A and a colon, through punctuation and EOS. No alternative, task or family labels enter this loss.
* **contrast** adds 30 times the sum of per-question candidate classification losses divided by N. For each question, the score of each candidate is its full conditional log probability including EOS, summed across suffix tokens. Use cross-entropy across the two or four answers from that training family only. The correct answer is already in the ordinary forward pass. Run the same prompt with each distractor by teacher forcing. Count and report this extra compute separately. No negatives for non-QA examples.

The coefficient 30 corresponds to 0.1011 times a mean ranking loss at corpus density. Its numeric scale is comparable to the added 0.1119 mean answer-loss coefficient in the other intervention. Gradient norms can differ. The signal varies with the batch's QA density. No coefficient tuning on validation. All evaluation uses ordinary unsmoothed likelihood and exact greedy generation.

## Decision

The seed-101 control solved zero complete v2 families and zero changed-answer v1 pairs. Report any change. To count as a clear advance for replication require at least four of 306 complete v2 families, four of 139 both-correct v1 pairs, and v2 prose perplexity no higher than the matched control at full precision. Four hits is the smallest count giving less than 2.5% probability of zero hits under simple same-size resampling of either list. This is a descriptive screen. Shared templates and examples preclude treating it as a formal independent significance test. Also report the 366 v2 pairs, candidate reversals and accuracy, repeated predictions, question-only generation and paired prose differences. Ranking alone cannot pass.

If both pass choose the higher minimum of the two exact success rates, then higher sum, then lower prose perplexity. Only a passing winner advances to signed ReLU seeds 202 and 303 and the same treatment on Semi 101, 202 and 303 against their own baselines. Otherwise inspect failures and consult Gemini before any further change. Keep 2.1M parameters, 30M–50M tokens and context 256 deferred.

## Independent retrieval diagnostic

A separate 3,122-update seed-101 Track C comparison tests the signed ReLU reference and cosine Q/K with ALiBi, with and without partial Q/K sharing. This compares packages of changes. It cannot identify an isolated effect of positional encoding. The original threshold is 361 of 450 fully correct scenes. These models do not enter the language comparison.
