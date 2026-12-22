# Does the projection matter when initialization is identical?

The [earlier coordinate audit](WORD_UNITS.md) compared a sparse positive start with a dense signed start. Four coordinates were its primary test. Eight looked promising in a secondary analysis. This new comparison fixes eight as primary before training new models. It tests one specific sentence-based retrieval architecture.

## Frozen design

Train 20 fresh networks, crossing two initializations with two update rules in seeds 401, 419, 431, 443 and 457. Use the same [sentence memory](scope.py) with 48 coordinates, 62 words, period boundaries, learned token strengths and priorities, separate address and content embeddings and independent decoder. Each seed supplies the same 99,900 examples in the same order to all four models. Use one pass of AdamW at 0.007, weight decay 0.001, gradient clipping at 1, batches of 64 and the last partial batch. Save the final checkpoint only.

- **Sparse** uses the original positive initializer. Each matrix has a random 12% base density, a small positive background and one boosted entry per column.
- **Dense** replaces key, value and decoder entries with independent absolute standard normal draws before the same projection. Initial scalar parameters are ones.
- **Projected** clamps each matrix entry to at least 0.00001 before normalizing each column after every update.
- **Free** starts with a byte-identical copy and omits that clamp. Signed values are allowed. Both update rules normalize columns and constrain strengths and priorities to [0.001, 4]. All losses and optimizers use ordinary signed arithmetic.

Use the [scope generator](../curriculum/scope_data.py) with ring seed 230503, the first seed searched from 170000 for which all 25 test pairs avoid the two older scope and varied validation and test sets. This uses pair identities alone. Pairs from older training sets may recur. No old weights enter. Verify the 250/25/25 partition, actual training pair membership and exactly one corresponding reserved pair per evaluation scene. The two additional pairs in each evaluation scene intentionally come from the training partition.

Open evaluation prompts only after all 20 runs finish and pass integrity checks. Rank coordinates on the validation `brief3` read vectors by mean square on a noun minus mean square on all other answers. Use the earlier audit’s disjoint controls minimizing one-to-one absolute differences in pooled validation mean squares. Freeze all masks, then apply each mask to every one of 2,700 test prompts and renormalize. Record both unconstrained predictions and predictions after removing selected or control coordinates over the whole vocabulary. Keep unsuccessful runs and prompts in all denominators.

## Primary comparison and checks

Compare **dense projected versus dense free, eight coordinates**. Count how many of the same 25 nouns pass in at least four of five seeds per condition. Report the difference in counts and paired seed results. A noun passes when removing its coordinates costs at least 50 percentage points of recall, other-answer accuracy falls by at most 5 points and the recall loss exceeds the matched control loss by at least 25 points. Guard against accuracy floors by also requiring at least 95% clean prompt accuracy, 90% complete six-query scenes and 95% clean recall for that noun. Report counts with and without these floors. The sparse conditions, size four and a sensitivity check requiring validation mismatch at most 10% are secondary. This is descriptive, with no significance claim.

For each noun report the fraction of squared value-column magnitude on the final validation-selected coordinates at initialization and after training. Also report the maximum attainable fraction at each time using that column’s own top coordinates. Average equally across nouns and seeds. Report pooled mean-square mismatch, target versus control read energy removed and the change in normalized read vectors, plus final negative weight counts. These measures distinguish initial concentration, training changes, and prediction effects. They cannot identify a semantic neuron, transfer to free text or separate every effect of a hard lower bound.

From the project root use `.venv/bin/python -B -m positive_lab.init_control --run --deadline UNIX_SECONDS` with a local cutoff. The original launch uses 05:55 IST on 22 December 2026. Existing verified checkpoints are reused. Results and an audit trail go to `positive_lab/runs/init_control/`.
