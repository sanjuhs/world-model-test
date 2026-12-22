# Phase 1 proposal review

**Recommend the three-arm v2 pilot at width 64.** Use the strict language and binding controls as separate experiments. Hold the width increase and 50M run. This review used existing weights and validation data. It did not change the Phase 0.5 decision or launch training.

## What the Food units actually do

I replayed the saved L8 masks of Semi seed 101. Both folds chose the same four units, 169, 181, 195 and 125. Summing their output vectors and applying the learned final normalization gain and vocabulary readout ranks pickle, fig, potato, cucumber and tomato highest. These five tokens are **all outside** the original Food list of apple, banana, orange, pear, egg, bun, sandwich and carrot. They were highlighted after the original results were known.

For each prefix I removed the selected units at the last prediction position, recomputed final normalization and scored the full vocabulary. The table shows the intact model minus the ablated model, first averaging positions within each token, then giving tokens equal weight. Positive values mean the units helped. The first two numeric columns are changes in total probability in percentage points.

| v1 validation targets | Original eight | Cited five | Correct token log probability, nats | Any selected unit active |
|---|---:|---:|---:|---:|
| Original eight Food tokens | −0.225 | +0.641 | −0.00346 | 60/564 |
| Five cited produce tokens | −0.327 | +1.278 | +0.08887 | 48/304 |

The five-token result is a real effect on these examples. All 48 firings came from just two exercise types, 37 from preference evidence and 11 from finding containers. None of the three cited-token prose positions activated the units. That is too little prose to test generalization. Restricting to complete words gives a similar +0.08906 nats for the cited five.

Holding the RMS denominator at its original value during the intervention changed the original Food-set result from −0.225 to +0.219 percentage points. Normalization does matter. The actual model recomputes that denominator, so the original result stands. The original Food control masks also had energy mismatches of 36.9% and 19.7%. Improve the controls and report the raw effects alongside them.

## Does category probability change the overall conclusion?

I applied the new metric to all six frozen language checkpoints from Track A. This uses the existing eight categories of eight nouns, both existing selection folds, and 3,999 v1 validation positions per checkpoint. At each held-out noun prefix the outcome is the probability of the whole eight-noun category. The adjusted effect subtracts the effect on other-category prefixes, then subtracts the same contrast for the matched control mask. The replay reproduced each original held-out word loss contrast within 0.00002 nats.

| Adjusted category probability gain in percentage points | Seed 101 | Seed 202 | Seed 303 | Mean |
|---|---:|---:|---:|---:|
| Semi | −0.140 | −0.358 | +0.035 | −0.154 |
| Transformer | +0.137 | −0.191 | +0.034 | −0.006 |

These results do not establish a consistent causal advantage for Semi. The produce observation warrants a broader probe. Selecting categories from exciting examples and evaluating those same examples would overstate the evidence.

## Changes to make before Phase 1

1. **Language pilot.** Train Semi, signed ReLU and the GELU Transformer from scratch on the same 10,000,536 v2 wave-one targets with seeds 101, 202 and 303. Keep eight layers, four heads and 128 context. Compare signed ReLU with the Transformer for activation effects, and Semi with signed ReLU for the constrained training recipe. The current [initialization](../../phase0_model.py#L161) clips Semi's output weights before step one. If the question is whether continued projection matters, give the ReLU pair identical initial output weights and document how that affects the GELU comparison, or add an initialization-matched control. The v2 experiment alone cannot attribute the earlier v1 win.
2. **Feature audit.** Keep the v1 L8 measurement for continuity. Test layers 2–7 by propagating interventions through the remaining layers. Report exact token loss, category probability and energy-matched controls. Keep vocabulary alignment as descriptive evidence. Only 56 of 64 old noun IDs meet the 32-example training requirement in wave-one prose. Across all 137,073 v2 validation prose targets, 50 of 64 occur at least once and only 20 appear in five or more documents. Select a separate whole-word lexicon from training only and freeze it before scoring. Report missing support, document counts and uncertainty. Use an independently sampled set of contexts for rare categories.
3. **Strict language comparison.** Start with the exact seed-101 asymmetric log-count bias and 3% smoothing recipe, then share only Q and K. Keep the original [0.04 V/O density and direct output matrix](../../phase0_model.py#L56). The [retrieval implementation](../../phase05_binding.py#L79) also transposes the output factor and [redraws both at 0.05](../../phase05_binding.py#L93). Reusing it unchanged would confound the comparison. The matched reference is 70.26 overall, 32.35 prose, L8 rank 5.92. Frozen zero with smoothing had the best v1 overall score at 68.13. Learned bias with smoothing led on v1 prose and v2.
4. **Binding controls.** Compare independent initialization, identical Q and K at initialization with separate trainable tensors, and permanent sharing. Verify equal starting logits for the last two. Q/K-only achieved 437/450 three-owner scenes and 372/450 four-owner scenes. In the two signed controls, cycling the owners changed just 56/2,700 Semi answers and 97/2,700 Transformer answers. That demonstrates weak owner tracking. A particular optimization saddle remains a hypothesis. Test an auxiliary prompt loss while keeping the original answer objective and RoPE fixed. Test positional changes separately.
5. **Conditional follow-ups.** Defer the hybrid until the clean v2 comparison. Change Q/K sharing and positional bias one at a time. The strict model already has [normalization and divisive suppression](../../phase0_model.py#L107), which can shrink a channel. Low rank alone cannot prove an inability to forget. Test a capacity-matched residual change if the rank and task failures persist. If strict nonnegativity includes all arithmetic, specify how inhibition works without a signed subtraction.

The [legacy scores](../phase05/LEGACY_STATUS.md) check out. At width 128, signed scored 12.31 and tied B scored 32.43 prose perplexity. Tied B improved from 40.42. The original growing models do not determine the scaling behavior of the new fixed-depth architectures.

[Original review](../phase05/GEMINI_REVIEW.md) · [Category replay](check_mass.py) · [Per-fold results](mass.json) · [Food and coverage check](check_food.py) · [Food and coverage results](food.json)
