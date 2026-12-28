# What the earlier experiments support

This review checks archived metrics against the evaluation code and regenerated synthetic records. It leaves the historical scores intact. Only the [context audit](gemini_context_v2/REPORT.md) explicitly identifies Gemini Neon among the results discussed here. The other findings concern experiments and reporting across the project.

## Corrections to the context audit

* **Sample size.** The [machine-readable results](gemini_context_v2/results.json) give 662 windows and 38,321 targets for 600 validation records. All 15 checkpoints report 32,921 targets at positions ≥9. Use these counts in place of 637 windows and 27,828 late targets in the report.
* **Position zero.** The [loader](curriculum/loader.py) inserts the beginning-of-sequence token (BOS) once per record. Replaying the first 150 records per stage at length 128 gives 62 continuation windows with 1,941 scored targets. In those windows the [attention audit](gemini_context_v2/analyze_context.py) masks a content token when it masks key zero. Read `no_bos` as a position-zero ablation. The [corrected replay](gemini_context_v2/REPORT.md#rechecking-beginning-of-sequence-attention) now checks the token ID, reports initial and continuation windows separately, and changes the group means by at most 0.011 nats.
* **Distance and mechanism.** Across layers 2–8 the saved per-layer means of `mass_d9_plus_non_bos` span **34.2–78.6%** for the two C runs and tied B, and **27.5–69.6%** for the two signed runs, grouped across seeds. The report's lower bounds of 50% and 57% overstate consistency. The score called `content_var_share` squares averaged standard deviations and omits covariance. Treat it as a scale comparison. The [replay](gemini_context_v2/REPORT.md#rechecking-the-attention-ranges) computes both variances and covariance on matched rows and recovers ranges of 34.3–78.7% and 27.5–69.6% with the BOS correction. Test tying and positional bias separately in future training.
* **Context length.** Moving C from growing to mixed training reduced mean validation cross-entropy from 4.4631 to 4.4214. The gain from preserving context beyond the final token rose from 0.2653 to 0.3148, while the corresponding gains beyond four and eight tokens fell slightly. The [prefix probes](positive_lab/runs/context_v2/README.md) used 189,920, 91,074 and 45,429 targets respectively. Compare the same targets and randomizations at each cutoff before attributing the change to distances 2–4.

## Earlier controls and generalization

| Evidence | Interpretation and next check |
|---|---|
| [Stability pilot](gemini_stability/results.json) and [Phase 0](positive_lab/runs/phase0/results.json) | Stabilized C improved over raw C on both pilot seeds, with perplexity 98.80 and 108.14 versus 200.92 and 176.33. Several settings changed together. Both strict CP variants missed all four Phase 0 gates at seed 101. Vary one setting at a time and repeat across seeds before generalizing to other architectures. |
| [Phase 0.5](positive_lab/runs/phase05/results.json) and [Phase 1](positive_lab/runs/phase1/language.json) | Semi beat signed GELU on v1 validation prose perplexity (15.67 vs 16.91). On v2, signed ReLU scored 14.74, Semi 15.33 and signed GELU 17.03. Keep the activation-matched signed control and compare within each corpus. |
| [Phase 1.5](positive_lab/runs/phase15/language.json) | Correct individual answers rose from 77 to 149 of 636, but complete families rose from 0 to just 3 of 306 on one seed. Report both units and resample whole families for uncertainty. |
| [Track 1](positive_lab/runs/track1/results.json) | The three-owner task reached 445–447 of 450. On the separate Track 1C-v2 task, tying raised Semi from **1 to 91 of 400** familiar groups (+22.5 percentage points) on seed 101. The “91×” headline depends on a one-group baseline. Tied signed reached 179/400 familiar groups. All v2 arms scored zero on new names and nonce names. Repeat with held-out vocabularies and multiple seeds. |

## Track 10 and the synthetic test split

At commit `d2bddf8`, the [evaluator](positive_lab/track9_test_exam.py) ranked neurons on training records, then reported the best gating dose and steering strength on the test split. These are exploratory estimates. The [split audit](curriculum/corpus_v3.py) originally checked only nonempty prompts. It now also counts exact text matches across all records. Rebuilding v3 and comparing exact full text found **77 of 4,144** test records present in training, all prose (32 drone and 45 astronomy). The old first-160-per-source gating samples contained 15 drone and 42 astronomy repeats. Sorting by family ID also selected 80 stage-1 math items with just 35 distinct prompts.

For the 8-layer hybrid at 12,000 steps, the historical ratio divides the drone loss increase by the larger of 0.01 and the absolute mean loss change across stories, cooking and astronomy. All three rows below use the 0.01 floor. The control mean can also conceal changes in opposite directions.

| Saved run | Drone loss before → after gating 64 units | Mean control change | Ratio | Drone QA before → after, out of 80 |
|---|---:|---:|---:|---:|
| [101](positive_lab/runs/track10/sealed_test/t10_cleanrail_hybrid_w192_8L_boost12000.json) | 0.5013 → 2.0295 | ≈0 | 152.82× | 72 → 72 |
| [202](positive_lab/runs/track10/sealed_test_multiseed/t10_cleanrail_hybrid_w192_8L_boost12000_s202.json) | 0.4943 → 1.8157 | +0.0007 | 132.14× | 77 → 77 |
| [303](positive_lab/runs/track10/sealed_test_multiseed/t10_cleanrail_hybrid_w192_8L_boost12000_s303.json) | 0.5550 → 1.8244 | ≈0 | 126.94× | 63 → 57 |

The intervention changed average next-token loss. These QA counts give little evidence of reliable knowledge removal. For a confirmatory run, freeze the dose, steering strength and checkpoint on validation, use fresh held-out families, match architectural training budgets, and publish per-domain losses, random-mask comparisons and paired QA changes. See the [revised Track 10 report](TRACK_10_HYBRID_TRITON_REPORT.md) for limitations.

## Reproduce the synthetic sampling check

From this directory with the v3 dependencies installed, build the corpus in a clean checkout and run the audit. Training and checkpoint files are unnecessary.

```sh
python -m curriculum.corpus_v3 --build
python -m positive_lab.v3_sampling
python -m unittest positive_lab.test_v3_sampling
```

The [revised sampler](positive_lab/v3_sampling.py) excludes entire families with exact training-text matches. It selects distinct prompts or prose, keeps families intact and cycles through stages, sources and QA/prose groups. It prioritizes examples available in fewer stages and breaks ties by the SHA-256 hash of the family ID. Exact filtering still allows related templates across splits.

| Rebuilt v3 test sample | Historical | Revised |
|---|---:|---:|
| Total records scored for full-split metrics | 4,144 | 3,293 after removing 77 training matches and 774 duplicate or associated records |
| Distinct arithmetic prompts in 80 items | 35 | 80, with 20 per stage |
| Distinct drone QA prompts in 80 items | 57 | 80, with 20 per stage |
| Distinct control QA prompts in 80 items | 54 | 80, with 20 per stage |
| Gating loss records, drone / cooking / astronomy | 160 / 160 / 160 | 112 / 56 / 88, split equally across stages within each source |

The new counts describe samples only. Earlier model scores require a fresh run to compare under this protocol. New default results use `positive_lab/runs/track2/balanced`, `track3/balanced`, `track4/balanced_scale`, `track4/balanced_gating` and `track9/balanced_test` or `track10/balanced_test`. The historical report generators still read the older directories. The [test evaluator](positive_lab/track9_test_exam.py) also accepts `--scale-dir` for a specific checkpoint directory.

### Tune on validation, then run a fixed test

The Track 9 and 10 checkpoints are absent from the public restore manifests. With locally trained checkpoints available, run the validation sweep first. Choose the checkpoint, mask size and steering strength on validation. The second command illustrates a fixed test with one positive value per intervention and both zero baselines. Replace the example values with the choices made before looking at test results.

```sh
python -m positive_lab.track9_test_exam --suite track10 --split val
python -m positive_lab.track9_test_exam --suite track10 --split test --only t10_cleanrail_hybrid_w192_8L_boost12000 --doses 0,64 --alphas 0,1
```

Validation writes to `balanced_val`. Test requires a fixed pair unless `--exploratory-sweep` is supplied. That flag permits the historical parameter grid on the revised samples and writes sweeps to `balanced_exploratory_test`. Read `selection.sweep` in the JSON to see how the settings were chosen. Previous use of the same test split still limits confirmatory claims.
