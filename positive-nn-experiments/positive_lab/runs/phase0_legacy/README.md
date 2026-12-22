# Archived models on the Phase 0 checks

Seed 101, width 64, eight layers, 10,001,748 training targets. All four v1 validation stages are pooled by scored token. PPL is perplexity. The last two columns show the change in cross-entropy in nats per target after replacing the indicated attention updates with layer-specific training means. Positive values indicate that replacement hurts predictions.

| Schedule | Model | PPL | Prose PPL | L8 rank | L8 top energy | L2–8 VO ranks | ΔCE L2–8 | ΔCE L3–8 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| growing64 | C | 91.75 | 46.05 | 2.06 | 88.7% | 1.01, 1.37, 1.15, 2.46, 1.22, 5.51, 1.29 | -0.0280 | -0.0357 |
| growing64 | signed | 53.91 | 18.55 | 30.29 | 23.4% | 18.68, 9.67, 6.55, 2.94, 3.73, 1.79, 3.33 | +0.6264 | +0.1325 |
| tied64 | tied_B | 96.56 | 46.63 | 2.74 | 82.7% | 1.11, 2.06, 1.06, 2.21, 1.00, 1.57, 1.07 | +0.0333 | -0.0095 |
| mixed64 | C | 82.68 | 39.79 | 2.32 | 86.7% | 1.19, 1.58, 1.08, 2.38, 1.16, 1.90, 1.28 | +0.0710 | +0.0336 |
| growing64 | A | 112.39 | 51.73 | 2.14 | 88.0% | 5.96, 5.30, 4.59, 3.54, 3.57, 3.03, 3.46 | +0.0373 | -0.0190 |
| growing64 | B | 129.93 | 57.07 | 2.09 | 87.5% | 5.29, 4.42, 4.42, 6.68, 5.26, 5.14, 4.90 | +0.0519 | -0.0025 |
| tied64 | tied_signed | 70.27 | 23.61 | 12.69 | 47.9% | 13.23, 3.43, 3.94, 1.98, 2.67, 1.30, 2.10 | +2.5456 | +1.6503 |

Rank is the exponential entropy of normalized squared singular values. State geometry uses uncentered final hidden vectors. VO uses the full value-output product, including both tied factors where applicable. A low rank describes concentration. It cannot by itself identify a cause or establish that every attention output is constant.

Replaying the original updates exactly recovers each layer on a training batch. The eight-token gains agree with the archived validation probes within 0.000001 nats. The original diagnostic did not specify its exact ablation sample or calibration data, so its numerical values can differ from this full validation check.

[Results and provenance](results.json) · [Adapter](../../phase0_legacy.py) · [Validation methods](../../phase0_health.py)
