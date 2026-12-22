# Phase 0 · Pause before scaling

Seed 101 · 64 channels · 4 heads · 8 fixed layers · 10,001,748 shuffled v1 training targets per language model. Validation only. The Transformer and semi-nonnegative network are controls. Only the two fully nonnegative models are eligible. All four checks must pass in the same row.

| Model | Parameters | Language | Deep attention | State and context | Binding |
|---|---:|---|---|---|---|
| nonneg_asym | 791,553 | Fail | Fail | Fail | Fail |
| nonneg_cp | 726,017 | Fail | Fail | Fail | Fail |
| true_transformer | 922,688 | Pass | Pass | Pass | Fail |
| semi_nonnegative | 922,688 | Pass | Fail | Pass | Fail |

## What held back the strict models

**nonneg_asym**

- overall PPL 147.49 must be below 55.
- prose PPL 37.20 must be below 30.
- VO rank at or below 5 in layer(s) 4, 7.
- layer 8 rank 8.26 must exceed 10.
- 1/450 complete scenes, at least 361 needed.

**nonneg_cp**

- overall PPL 144.91 must be below 55.
- prose PPL 42.59 must be below 30.
- VO rank at or below 5 in layer(s) 4, 5, 6, 7.
- layer 8 rank 6.22 must exceed 10.
- 309/450 complete scenes, at least 361 needed.

## Language and mechanism

The previous-token baseline scored 69.731 overall and 42.356 on prose. The screen also requires below 55 and 30, respectively. Lower perplexity is better. All models use the same 256,834 validation targets including 102,573 prose tokens.

| Model | Overall PPL | Prose PPL | Min VO rank L2–8 | ΔCE L2–8 | ΔCE L3–8 | L8 rank | Top energy | Gain 8 | Prose gain 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nonneg_asym | 147.493 | 37.201 | 4.48 | +0.7471 | +0.3860 | 8.26 | 58.7% | +0.03003 | +0.00188 |
| nonneg_cp | 144.913 | 42.588 | 2.68 | +0.5518 | +0.4970 | 6.22 | 65.0% | +0.03134 | +0.00162 |
| true_transformer | 48.656 | 16.800 | 11.70 | +1.0429 | +0.7091 | 32.51 | 14.7% | +0.17356 | +0.01493 |
| semi_nonnegative | 45.177 | 15.735 | 3.58 | +1.5452 | +1.2199 | 29.22 | 18.5% | +0.19898 | +0.01489 |

ΔCE is the loss increase after replacing attention updates with fixed training means. Positive values indicate useful variation. L3–8 is a secondary check. VO rank measures the spectrum of the effective weight product. A low value alone cannot establish constant outputs.

Gain 8 compares matched validation positions with identical final eight tokens (45,429 positions, 2,236 prose). Many earlier prefixes are also identical. A positive value means the correct earlier context helped on this subset. The suffix-only negative control has zero gain. All differences are in nats per token.

## Complete scenes versus individual prompts

Separate copies were trained from scratch on mixed-length retrieval. A scene needs six correct answers for the three owners across both clause orders. Only the brief question on three owners counts toward the gate.

| Model | Three brief scenes | Three brief prompts | Three full scenes | Four brief scenes |
|---|---:|---:|---:|---:|
| nonneg_asym | 1/450 (0.22%) | 916/2700 (33.93%) | 1/450 | 0/450 |
| nonneg_cp | 309/450 (68.67%) | 2525/2700 (93.52%) | 310/450 | 124/450 |
| true_transformer | 0/450 (0.00%) | 893/2700 (33.07%) | 0/450 | 0/450 |
| semi_nonnegative | 0/450 (0.00%) | 895/2700 (33.15%) | 0/450 | 0/450 |

This one-seed pilot combines several repairs and varies the parameter count. It can exclude a configuration under these rules. It cannot identify a unique root cause, prove a general limitation of positive models or establish reliability across seeds.

[Methods and thresholds](../../PHASE0.md) · [Full results and hashes](results.json) · [Archived model check](../phase0_legacy/README.md) · [Layer measurements](layers/)

[Binding errors and name swaps](../phase0_binding/errors_101.md) · [Passage controls](../phase0_evidence/README.md) · [Temperature check](confidence/README.md)
