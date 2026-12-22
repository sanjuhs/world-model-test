# Do a few coordinates matter specifically for one object name?

This exploratory audit is specified before inspecting the [scope study](SCOPE.md) outcomes. It tests the **48-dimensional content vector after retrieval and before normalization**. An effect here could arise entirely from the learned content embeddings and decoder. It would leave the owner lookup mechanism unexplained.

## Frozen comparison

Require a complete 40-run scope summary and verify all source and checkpoint hashes. Use all five seeds 331, 347, 359, 373 and 389 for both sentence memories. Use the three-owner short question (`brief3`) in validation for selection and in test for measurement. Each split has 450 scenes and 2,700 prompts. Keep the original order, all owner queries, both fact orders and all initial errors. The same nouns and syntax recur. The reserved noun pairs differ across splits.

For each checkpoint and all 25 nouns, rank coordinates by their validation mean squared read value when that noun is the answer minus the mean square on every other prompt. Square before any normalization. Ties favor lower indices. **The primary mask removes the first four coordinates.** Repeat separately at 1, 8 and 12. No choice depends on a test outcome.

For each selected set, choose an equally large disjoint control set from that checkpoint. Match the pooled mean square across all validation prompts one-to-one, minimizing total absolute difference. Sort by pooled mean square and then index. Dynamic programming permits skipping a candidate, preferring a skip on ties. Report individual matches and imbalance as the sum of absolute differences divided by the average of the two sets’ summed mean squares. Both sums zero gives zero imbalance. A secondary check requires imbalance at most 10%. Controls can differ in readout direction and in activity on a given noun. Masks for different nouns may overlap.

## Measure behavior and motion separately

For **each** noun, apply both fixed masks to **every** test prompt. Zero the chosen coordinates, normalize again with the original epsilon and score the full 62-word vocabulary. Do not recompute attention. No test answer selects a mask. Verify the clean scores against the original forward pass, the saved prompt and scene counts, and the original evaluation code. Compare the two edited predictions with that same clean output.

The primary outcome counts nouns that meet all three conditions in at least four of five seeds, separately per architecture.

- Target recall drops at least 50 percentage points.
- Accuracy on all other answers drops at most 5 points.
- Target recall drops at least 25 points more than under the matched control.

Drops use clean minus edited accuracy, including both losses and recoveries. Separately report other-answer prompts whose story excludes the noun. Report the fraction of read energy removed, mean target-word logit decrease, and prediction changes. A large activation or logit change alone cannot qualify a noun. Average nouns equally within each seed and show every seed. Also pool prompt counts in the JSON. The 10% match check and all other mask sizes are secondary and cannot replace the primary result.

The criterion is descriptive. Five seeds reuse examples, the masks overlap and coordinate numbers have no shared identity across initializations. Even a reproducible result would apply to word selection in this specialized memory. For the signed model a common orthogonal rotation of content vectors and decoder columns preserves logits while changing individual coordinates.

After the scope run, use `.venv/bin/python -B -m positive_lab.word_units --run` from the project root. The report and raw metrics go in `positive_lab/runs/word_units/`. Tests use random models, validation and synthetic data only.
