# Can one temperature explain the perplexity gap?

**Validation-only diagnostic. Choices fixed before measuring any logits.** The question is whether changing confidence alone closes the language modeling gap to a smoothed bigram while leaving top-1 predictions unchanged. The earlier study motivated this question, so this comparison is exploratory. Its scoring records are held out of temperature selection, but the wider research project has already used this validation set.

## Models and data

Use the frozen stage-four checkpoints from growing64 (signed, A, B, C) and tied64 (tied_B, tied_signed), all with seeds 101, 202 and 303. Evaluate the final exit only. Include the same bigram as the language evaluation. Count previous-token transitions once from the four training files with BOS at each record start. Add 0.5 to the unigram counts and use that smoothed distribution as a prior of mass 10 in each bigram row. Reconstructing this fixed baseline is the only use of training examples. No model parameters or buffers are updated. No test files are opened.

Use all 4,225 validation records (256,834 target tokens) and the existing vocabulary, BOS, EOS and 128-position windows. Exclude repeated context and padding. The story column includes all language-model passages. Exercise loss includes complete question and writing records, including prompts.

## Deterministic split

Keep each assignment group together. Use the TinyStories source row for story identity and the exact context for other ungrouped records. Fall back to the record ID for empty contexts. Verify that no group, source story, record ID or complete nonempty context crosses halves. Assign records before windowing.

Stratify by stage and response mode. Give each stratum half of its records, rounded down, for calibration. Give one extra record to the earliest odd strata in ascending stage and mode order until the calibration quota reaches 2,112. The scoring side has 2,113. Within each stratum process larger groups first, breaking ties by SHA-256 of the group key prefixed with `calibration-v1/`. Send the next group to the smaller side by record count, preferring calibration on equal counts and respecting both capacities. This uses no scores or labels. Token counts may differ. The results include counts and SHA-256 digests of each half’s sorted record IDs, one per line with a final newline.

## One scalar per checkpoint and one for the bigram

Divide the final logits by a positive temperature multiplier. For the bigram use the logarithm of its smoothed conditional probabilities as logits. Try exactly **0.50, 0.625, 0.75, 0.875, 1.00, 1.125, 1.25, 1.50 and 2.00**. A value below one sharpens the distribution. A value above one softens it. Pick the minimum pooled calibration negative log likelihood across all modes and stages. Resolve exact ties by closeness to one, then choose the smaller multiplier. The multiplier is shared across all tokens and tasks for that model and seed. Reaching a boundary does not expand the grid.

Freeze that scalar before processing the scoring half. For the original and selected temperatures, compute token-weighted cross-entropy in nats and exponentiate it for perplexity. Report story, exercise and combined scores. Verify exact equality of top-1 IDs before and after scaling for every scored token. Also report top-label calibration error using ten equal-width confidence bins, weighted by each bin's token share. A confidence exactly on a boundary enters the higher bin, with 1.0 in the last bin.

## Reading the result

For each arm, subtract the bigram’s scoring cross-entropy from the mean scoring cross-entropy of its three seeds. Compare the unscaled gap with the gap after **both** sides have the same calibration opportunity. A positive gap means worse perplexity. A smaller positive gap means partial recovery. A previously positive gap that reaches zero or below has closed on this subset. Report each seed so that an average cannot hide opposite directions. Compare top-1 accuracy and calibration separately. One successful or unsuccessful grid search cannot settle whether representations or reasoning improved.

Scoring streams batches and reuses the logits for every multiplier. Only counts, losses, calibration bins, hashes and summary metrics are saved. Run from the experiment root with `.venv/bin/python -B -m positive_lab.calibration --run`.
