# Phase 1 feature audit

## Fixed sample

The [inventory](lexicon.json) uses 64 lowercase words from a document-frequency listing of 42,068 wave-one training stories, dialogues and creative stories. The eight groups are human choices. Each word must encode as one leading-space token. Its right edge must be a word boundary and cannot touch a hyphen or apostrophe. The inventory was frozen before checking validation coverage. No words get replaced for low coverage.

Draw 32 distinct training documents per word, seed 371405. Keep the first qualifying occurrence per document and word in both selection and scoring, respecting the training window and overlap mask. Validation includes all four waves of the same three prose sources. Require disjoint document IDs, families and normalized text between training and validation. Use alternating columns within each group for selection and evaluation, reversing the split for a second fold. A word is held out from feature selection in its scoring fold. The language model can have encountered it during training.

## Selection and interventions

At each of layers 2–8, rank units by their target-minus-other mean contribution length divided by pooled standard deviation. Contribution length is absolute activation times the norm of the unit's output row. Select four. Match a disjoint set of four on pooled mean squared contribution length, minimizing summed absolute differences. Both steps use only that fold's training prefixes. Report raw full removal of each set.

To control for differences in perturbation size, measure the mean squared length of the **combined** removed residual vector on those same training prefixes. Attenuate the stronger of the two interventions by the square root of the weaker-to-stronger energy ratio. This matches the two training energies without amplifying any unit. Report retained scale and validation imbalance. No validation value sets a scale.

Intervene at the position that predicts the word. For each layer separately, pass the changed state through all subsequent blocks and the true readout, including its final RMS normalization. Earlier positions are unchanged by causality, so their keys and values can be reused. Check this implementation against full-sequence recomputation. Each intervention starts from the intact model.

## Outcomes

- **Token CE** is edited minus clean next-token loss over the full vocabulary in nats.
- **Category mass** is clean minus edited probability, in percentage points, summed over all eight token IDs of the selected category. The measured targets are whole words. The predicted token mass can include continuations of longer words.
- **Raw** is the effect of completely removing the selected units. **Adjusted** subtracts the size-matched control effect from the size-matched selected effect. Positive means the selected units support the measured outcome more than their controls. **Specificity** additionally subtracts the effect on the other seven categories. Each result weights documents equally within word, then words, categories and folds equally. Layers 2–7 are averaged equally and shown individually. Layer 8 is separate.
- **Selectivity** compares the target and other mean contribution lengths on held-out words as a difference divided by their sum. Both zero gives zero. Effective unit count is the squared sum of contribution lengths divided by the sum of squared lengths, averaged over scored positions. Silent updates count as zero.
- The descriptive logit lens projects the sum of the four output rows, weighted by the learned final RMSNorm gains, into the vocabulary. Its rankings omit the activations, RMS denominator, bias and later layers. It cannot determine a causal effect.

## Historical comparison

For continuity, repeat the [v1 L8 selection](../../../phase05_features.py) on each new frozen checkpoint. Use the original 64 noun IDs, random training occurrences, historical masks and all validation matches, including exercise positions and partial words. Preserve the original selected-minus-control specificity under the field `adjusted` in `v1_l8`. The v2 prose analysis is separate. Both studies use validation data, with no test scoring. Repeated documents, related vocabulary and shared templates limit interpretation.
