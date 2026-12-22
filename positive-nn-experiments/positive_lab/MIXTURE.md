# Can a frozen language model improve a calibrated bigram?

**Exploratory validation protocol, fixed before computing any mixture scores.** The previous scalar calibration run showed that a fully nonnegative model could lead in top-1 accuracy while trailing the bigram in perplexity. The next question is whether a combination can assign higher probability to observed tokens than the bigram alone.

## Fixed comparison

The primary comparison is **tied_B plus the bigram versus the same calibrated bigram alone**, on overall scoring-half cross-entropy in nats per token. Include seeds 101, 202 and 303 and report each difference and the three-seed arithmetic mean. A negative difference favors the mixture. Report the number of seeds with lower, equal and higher loss. The secondary models are signed, A, B, C and tied_signed, with the same seeds. Compare against the calibrated language model alone as well. An interior mixture beating both components supports complementary predictions on this corpus. A boundary solution simply selects one component.

This evaluates a separate count-assisted predictor that requires the training counts at inference time. Its results do not establish improved standalone model quality, internal concept separation or reasoning. The scoring records are shared across seeds. This is a follow-up on previously studied validation data. Scores are descriptive and cannot serve as an independent final test.

## Frozen data and temperatures

Read the [previous calibration scores](runs/calibration/scores.json) and reproduce the [same grouping and windowing](CALIBRATION.md). Require the recorded source, checkpoint, corpus and split hashes to match. Use only training counts and the following validation partitions.

| Partition | Records | Targets | Sorted record ID SHA-256 |
|---|---:|---:|---|
| Fit | 2,112 | 128,931 | `6e30cf1dc22e726835bcff073b40aa1f5ea0d8042de2a76c2258ce1c83473715` |
| Score | 2,113 | 127,903 | `a7e3d549511baa5d1de36ddd69e0006487b2c568b39cdac502b56aa0d09c817d` |

Use the existing bigram counts with a unigram pseudocount of 0.5 and prior mass 10. Use exactly the temperature already selected on the fitting half for each checkpoint and for the bigram. Freeze those temperatures. Use the stage-four model's final exit in evaluation mode. No parameter updates or test access. Verify that the component losses reproduce the earlier calibrated results within 0.000001 nats per token and that scoring-half component top-1 counts match.

## Fit one global mixing weight

For each checkpoint and seed, mix the two **normalized token probabilities** at every position.

    p(token) = (1 − α) × p_bigram(token) + α × p_language_model(token)

Use the 21 values α = 0, 0.05, 0.10, …, 1. Choose the smallest pooled fitting-half cross-entropy across all stages and modes. In an exact tie use the smaller α. Freeze α before evaluating this pair on the scoring half. Use it unchanged for prose and exercises. There is no per-token routing or domain selection.

For the bigram alone, the language model alone, and their mixture, report scoring-half token-weighted cross-entropy, perplexity (the exponential of that cross-entropy), and top-1 accuracy overall, on prose, and on exercises. Prose covers language-model passages. Exercises include prompts as well as answers. BOS provides context, EOS is scored, and padding and repeated window prefixes are ignored. Compare top-1 choices over the full vocabulary with the lowest token ID breaking ties. The selection criterion uses only fitting loss.

Run from the experiment root on one CPU thread.

```sh
.venv/bin/python -B -m unittest positive_lab.test_mixture
.venv/bin/python -B -m positive_lab.mixture --run
.venv/bin/python -B -m positive_lab.mixture --verify
```

The verification command checks provenance, component controls, grid selection, metric identities, paired changes, and report consistency from saved results. It performs no model inference.
