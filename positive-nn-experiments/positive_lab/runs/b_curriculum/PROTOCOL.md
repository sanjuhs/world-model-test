# Does an early copying curriculum help original B learn retrieval?

Exploratory protocol written before running these comparisons. Previous studies on the same benchmark guided the question. These are follow-up results on familiar test stories, not an independent confirmation on new material.

## Intervention

Use the original `Tiny` network from `network.py` with ordinary learned distance biases in both layers. B divides squared activation values by a positive group denominator. Its threshold buffers remain unused. The signed control uses ReLU. Both have two layers, two heads, width 48 and the original 50-word vocabulary. Only the last exit is supervised, with full-vocabulary cross-entropy. There is no candidate list or extra supervision.

For each seed (17, 29, 41, 53, 67), sample 600 batches of 64 using only the original training split. Each batch samples 32 complete owner-swap pairs with replacement. Each pair answers once at each noun location. Both variants and both schedules share the exact minibatches for that seed.

- **Single owner.** For each row in the first 120 sampled batches, retain the queried person's clause and the complete query. The retained clause is selected by matching the final name, never by reading the answer. The nine-word example is "Ada kept the apple . Item kept by Ada". There is a single plausible object. Copying the object suffices.
- **Two owners.** The remaining 480 batches use both original clauses and the original query, always 14 words. Both object positions are equally common as labels in every batch.
- **Ordered.** Present all 120 single-owner batches first, then all 480 two-owner batches.
- **Shuffled.** Shuffle the difficulty labels of the first 500 updates with a seeded random permutation, preserving the order of minibatches within each difficulty. Use exactly the same final 100 two-owner batches as the ordered arm. This isolates when the easy lesson occurs while controlling for recent exposure.

Both arms use 38,400 examples, 499,200 input tokens, 600 AdamW updates at learning rate 0.007, weight decay 0.001 and gradient clipping at norm 1. Use one CPU thread and the same initialization per model and seed. Save and evaluate the final checkpoint without test-driven stopping or selection.

## Measurements

Primary endpoint for this follow-up is the fraction of 1,000 held-out pairs with both full-vocabulary argmax predictions correct. Also record individual accuracy and the fraction of 1,892 deduplicated stories answered correctly for both names in both clause orders. Use the latter metric on the original frame, the unseen 13-word "Item by NAME" and the 12-word "by NAME" query. Report each seed, paired differences and medians separately for B and signed. As in the original protocol, a strong result requires at least 90% of pairs and 95% individual accuracy.

A short single-owner query puts the correct object at the same distance from the final name as the *second* object in a two-owner prompt. Report the rate of selecting each object slot. A fixed-slot policy would score half the individual questions and zero pairs. Neither arm has a pure two-owner schedule, so the comparison estimates the effect of ordering this exact mixture. It does not estimate the effect of adding copying examples to the original training run.
