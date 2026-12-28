# Track 11 on matched validation text

**Can a model concentrate its activations without sacrificing predictive accuracy?** Semi-SwiGLU is a promising candidate. It came within 0.0052 perplexity of dense SwiGLU on the same text. Its previously recorded effective width was about eleven times smaller. How much of this effect comes from the sign constraint remains open.

This review uses six [published checkpoints](https://huggingface.co/sanjuhs/positive-nn-experiments-checkpoints/tree/d5130f1a00e58a382bc1fee917b4163d35b42876/track11/checkpoints_50m) and [archived results](../positive_lab/runs/track11/) from [revision 5d65c72](https://github.com/sanjuhs/world-model-test/tree/5d65c72214e63d3ac230866a0afad46b90ea8c58/positive-nn-experiments). All six models used training seed 101 and 147,456,000 targets. No Track 11 test scores were computed. See the [earlier experiment review](../EARLIER_REVIEW.md) for separate results on synthetic tasks.

## Same 65,536 predictions for each checkpoint

The old standalone evaluator seeded sampling with a process-dependent Python hash. The saved results lack offsets, so we cannot establish that different models saw identical text. Even the dense versus Semi ordering reversed between final training validation and standalone scoring. The replay selects 128 disjoint windows of 512 targets from the 1,100,020-token general-education validation shard. Its SHA-256 matches the [original manifest](../positive_lab/runs/track11/real_corpus_med250_manifest.json). All models use the same FP32 reference implementation on Apple MPS with Triton disabled.

| Model | Archived perplexity | Matched perplexity ↓ | Change from dense | Paired 95% interval | Archived effective width |
|---|---:|---:|---:|---:|---:|
| Dense SwiGLU | 57.04 | 56.71 | reference | — | 412.46 |
| Semi-SwiGLU | 56.13 | 56.71 | +0.01% | −0.84% to +0.87% | 36.52 |
| Signed TopK | 53.72 | 56.33 | −0.66% | −1.46% to +0.14% | 48.20 |
| CleanRail v2.4c | 66.39 | 68.27 | +20.39% | +19.26% to +21.47% | 26.67 |
| CleanRail v2.2 | 75.85 | 78.65 | +38.71% | +36.66% to +40.92% | 20.85 |
| CleanRail v2.3 hybrid | 78.87 | 81.79 | +44.24% | +41.71% to +47.13% | 15.44 |

TopK has the lowest point estimate. Both comparisons with dense allow small gains or losses. CleanRail v2.4c improves on v2.2 by **13.21%** on these windows (12.07% to 14.39% lower). It still trails dense by 20.39%. The archived effective width, squared L1 norm divided by squared L2 norm, measures activation concentration. Inference speed and the number of distinct concepts require separate measurements.

[Window losses and offsets](paired_results.json) let you recompute perplexity by exponentiating the mean negative log likelihood. The intervals use 10,000 paired bootstrap samples of windows with replacement. They describe uncertainty over sampled windows for these checkpoints. Training variation is unknown, and nearby windows can share documents. Differences from the archive could reflect both the selected text and numerical backend.

## Removing 512 units

We ranked units by the difference in mean absolute activation between a target domain and general education, scaled by the variation on general education. Ranking used 32,768 training positions per slice. Each evaluation used the same 12,288 validation targets per slice across four models. Increases in loss are in nats per target. Random denotes the mean of three equally sized random selections of active units. Controls are general education and the other two technical domains, including astrophysics.

| Model | Medicine Δ | Random Δ | Control mean Δ | Ratio | Aerospace Δ | Random Δ | Control mean Δ | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | .0429 | .0190 | .0158 | 2.72× | .0438 | .0205 | .0239 | 1.83× |
| Semi | .0624 | .0233 | .0143 | 4.38× | .0484 | .0235 | .0210 | 2.31× |
| TopK | .0569 | .0103 | .0141 | 4.04× | .0572 | .0164 | .0320 | 1.79× |
| CleanRail v2.4c | .0660 | .0131 | .0229 | 2.89× | .0790 | .0143 | .0376 | 2.10× |

**Targeted removal hurt prediction more than random removal in all eight comparisons.** The ratio divides the target change by the greater of 0.01 and the absolute mean change on controls. Averages can hide harm on one control. Removing TopK aerospace units increased astrophysics loss by .0584, slightly more than the aerospace change of .0572.

The [original validation sweep](../TRACK_11_REAL_ENGLISH_REPORT.md) recorded a medicine ratio of 11.87× for v2.4c. The smaller replay gives 2.89× and changes the ordering. Six of the seven reconstructed inputs are prefixes. This changes the ranking sample as well as the evaluation sample. A fixed 512 units also represents different fractions of different models. Treat the ordering as exploratory. Demonstrating loss of knowledge would require separate question-answering and transfer tests. The [raw results](gating_results.json) include selected neurons, individual controls and changes by window.

## Reproduce the checks

Run from `positive-nn-experiments/` with [Python 3.12 and the project dependencies](../../README.md#quick-start). The first command needs only NumPy. The second uses the standard library. Both work offline without checkpoints.

```bash
python -B track11_review/verify.py
python -B track11_review/sampler.py
```

[Sampler replay](sampler.json) simulates the historical training sampler at the recorded shard lengths. With 32 sequences per update, 8×4 and 16×2 used about 110.05M and 109.94M distinct target positions. They shared 73,230 distinct exact windows across 320,000 draws each. This simulation illustrates a confound. The original jobs did not log their draws.

To rerun inference, install PyArrow and have `curl` available. The scripts download about 1.22 GiB of [verified weights](weights.json) and 310 MiB of pinned FineWeb-Edu data. Allow space for a temporary sparse Parquet file with a logical size of 2.15 GB. The [reconstruction script](rebuild_inputs.py) reads the first 108,000 rows, writes only training and validation inputs and verifies all seven digests. The [reconstructed tokenizer](tokenizer_32k.json) reproduces the entire archived general-education validation shard. The original manifest omitted its tokenizer hash, so byte identity of the original tokenizer remains unknown. See [data and model terms](../../LICENSING.md).

```bash
python -m pip install pyarrow==27.0.0
work=.track11-replay
python -B track11_review/fetch_weights.py --weights "$work/weights"
python -B track11_review/rebuild_inputs.py --output "$work/inputs"
python -B track11_review/checkpoints.py --weights "$work/weights" \
  --inputs "$work/inputs" --output "$work/checks.json"
python -B track11_review/paired_eval.py --weights "$work/weights" \
  --validation "$work/inputs/val_general_edu.bin" --device cpu --output "$work/paired.json"
python -B track11_review/paired_gating.py --weights "$work/weights" \
  --inputs "$work/inputs" --device cpu --output "$work/gating.json"
```

Use `--device mps` to match the archived replay, or `--device cuda` for a CUDA device. Backend rounding can change scores or the ordering of close neurons. Choose fresh output paths on a second run. The [checkpoint checks](checkpoint_checks.json) ran on CPU and covered metadata, finite gradients, a causal prefix check and nonnegativity on the strict models.

## Before scaling

1. **Run a matched comparison at the current size.** Train dense, TopK, Semi, the new signed ReLU control and v2.4c with seeds 101, 202 and 303. Use the same corpus manifest, global batches, hardware, precision, curriculum, token counts and learning-rate search budget. Rerun seed 101 because the sampler changed. The [new control](../positive_lab/test_track11_control.py) starts with Semi's weights and predictions. Both use ReLU(gate) × ReLU(up), a normalized down projection and a scale. Only Semi projects the down weights back to nonnegative values after each update. Its tied vocabulary readout is signed.
2. **Decide what counts as success before training.** For language quality, a suggested starting budget is at most 2% higher perplexity than dense on a fixed mix of validation domains. Publish the mixture, losses for each domain, uncertainty across seeds and paired document samples. The present one-slice comparison cannot certify this target. Evaluate reasoning answers separately from prose prediction.
3. **Measure behavior and spillover.** Compare targeted units with random, layer-matched and activation-energy-matched selections. Report equal fractions removed and compare at equal control-loss budgets. Include stories, reasoning, novel names, paraphrases and independent domain QA. Select the dose on validation, freeze it and score the held-out split once.
4. **Check capacity before paying for a larger run.** Only 1 of 3,072 final v2.4c MLP gates equals its cap of 6. Follow the fraction through training, then vary only the cap in a small trial if warranted. With this vocabulary the nominal 125M preset contains about 105.47M strict sbipolar or 110.12M dense parameters.
