# Phase 0 review · hold the scale-up

Neither fully nonnegative architecture cleared all four gates. This pilot stopped at width 64 after one seed. The other session's independently launched legacy experiments are outside this decision.

## What was measured

Seed 101, eight fixed layers, four heads, context 128. Each language model saw exactly the existing mixed64 order of 10,001,748 v1 targets. Scores pool all 256,834 validation targets, including 102,573 prose tokens. The previous-token baseline is 69.73 overall and 42.36 on prose here. The 55 and 30 targets are additional requirements. No new test-set scoring or larger training run was used.

The strict models have nonnegative per-channel residual gates initialized at 0.1, a smooth divisive update, exponential distance decay, two heads including self and two reading the past, a tied 4d MLP with fourth-power competition on unit inputs, and a nonnegative output bias. CP ties both Q/K and the value/output factors. The asymmetric arm unties both. The Transformer has pre-RMSNorm, RoPE, 4d GELU and standard residuals. The semi-nonnegative arm uses the signed backbone with ReLU and nonnegative MLP output weights. Both controls have 922,688 parameters, compared with 791,553 asymmetric and 726,017 tied. Several changes were bundled, so no single repair can be credited.

## The four checks

| Model | PPL overall / prose | Min VO rank / ΔCE | L8 rank | 8-token gain overall / prose | Scenes | Gates passed |
|---|---:|---:|---:|---:|---:|---|
| Required | <55 / <30 | >5 / >0.15 | >10 | ≥0.020 / >0 | ≥361 | All four in one strict model |
| Asymmetric | 147.49 / 37.20 | 4.48 / +0.747 | 8.26 | +0.0300 / +0.0019 | 1 | None |
| Tied CP | 144.91 / 42.59 | 2.68 / +0.552 | 6.22 | +0.0313 / +0.0016 | 309 | None |
| Transformer | 48.66 / 16.80 | 11.70 / +1.043 | 32.51 | +0.1736 / +0.0149 | 0 | Language, attention and context |
| Semi-nonnegative | 45.18 / 15.73 | 3.58 / +1.545 | 29.22 | +0.1990 / +0.0149 | 0 | Language and context |

**Useful deep attention returned in both strict models.** Loss rose by more than the 0.15 requirement after replacing layers 2–8 with training means. Removing variation in layers 3–8 alone also cost 0.386 and 0.497 nats respectively. However, VO rank missed the cutoff in asymmetric layers 4 and 7 and tied layers 4–7. These are effective ranks of V O or B Bᵀ, using entropy of squared singular values. They describe linear maps. The interventions measure the usefulness of the updates on actual inputs.

**Context improved, with residual concentration.** Both strict models passed the two gain thresholds. The earlier context helped much less on prose, where many matched positions had identical earlier prefixes. The leading direction still held 58.7% of asymmetric and 65.0% of CP state energy. That kept final effective rank below the cutoff in both. The context test matches exactly eight preceding tokens across 45,429 validation positions including just 2,236 prose positions.

**The largest language deficit was on exercises.** With prompts included, full validation exercise PPL was 368.59 for asymmetric, 327.14 for tied CP, 98.67 for Transformer and 91.10 for semi-nonnegative. Asymmetric beat the actual prose bigram but missed the stricter 30 target. Semi-nonnegative had the best language result in this seed. It missed the attention criterion only because layer 2 had VO rank 3.58.

## Where the original diagnosis holds

Seven archived seed-101 checkpoints were re-evaluated. The five fully or partly constrained A/B/C/tied-B cases had final state rank 2.06–2.74 and 82.7–88.7% of state energy in one direction. With fixed attention means from 39,193 training targets, only growing C improved when layers 2–8 were replaced. The loss changes ranged from −0.028 to +0.071, all below +0.15. Starting replacement at layer 3 helped four of five. The evidence supports weak deep attention and concentrated states. It does not establish that every layer is constant or that one particular design choice caused it.

## Why the retrieval gate failed

The binding experiment trains separate copies from scratch. Every model saw the same 99,900 mixed-length questions. A whole scene needs all six decisions correct across both clause orders. The held-out validation question is one word shorter than any training question. This experiment changed the network, seed, optimizer schedule and partition from the archived five-seed study.

* **Tied CP** answered 2,525 of 2,700 questions correctly but solved 309 of 450 scenes. It needed 361. One wrong answer spoiled 108 of the 141 missed scenes. The middle owner accounted for 107 of 175 mistakes and was hardest at every owner-to-item distance. Across five question forms it solved 309–313 scenes. Cycling just the names in the facts changed 93.15% of predictions and both assignments were correct on 87.67% of prompts.
* **Asymmetric** solved 1 scene. Its top three words were exactly the three listed objects on every prompt. Cycling the names changed the answer only 21 times out of 2,700. It recalled the objects but rarely used who held them.
* **Both controls** solved 0 complete scenes. Each gave the same item for all three queries in more than 90% of fixed-order groups. The contrast with CP deserves replication. One seed cannot distinguish a systematic advantage from sensitivity to training conditions.

## How much of the language gap is confidence?

The existing calibration protocol selected a single temperature per frozen predictor on 128,931 validation tokens and scored the remaining 127,903. This is separate from the gate. The most likely word was unchanged on every token.

| Model | Top-1 accuracy | Mean confidence before scaling | Overall PPL before → after | Prose PPL before → after |
|---|---:|---:|---:|---:|
| Previous token | 30.14% | 35.63% | 69.07 → 56.58 | 41.53 → 46.34 |
| Asymmetric | 39.16% | 50.78% | 147.06 → 78.07 | 36.28 → 46.63 |
| Tied CP | 37.03% | 45.71% | 143.19 → 86.48 | 41.39 → 53.49 |

The strict models more often picked the right next word than the bigram. When they missed, they often assigned too little probability to the right word. Softening predictions lowered overall loss substantially, especially for exercise tokens. It worsened prose and left both behind the equally calibrated bigram. The gate uses the original scores.

## Does the language model use the passage?

On 2,909 matched questions, changing to another passage of the same length reduced exact accuracy by 0.00 percentage points for asymmetric, 0.28 for CP, 1.82 for Transformer and 2.23 for semi-nonnegative. Across the 139 equal-length passage pairs with different correct answers, the four models got both assignments right on 0, 0, 2 and 1 pairs, respectively. The supervised CP retrieval result does not carry over to this language-model probe.

## Questions for review before any further run

1. Which isolated change would best explain the high exercise loss? The strict models showed improved ranks and context use alongside worse perplexity than the archived mixed C. A comparison holding data order and optimizer fixed could separate readout and base-rate effects from residual changes.
2. Does the CP retrieval advantage follow from Q/K tying, value/output tying, or the interaction? In any future ablation, hold the MLP and sequence rules fixed and vary one tie at a time. Include middle-owner error counts and the name-cycle control.
3. Is a minimum per-layer VO rank a useful scaling criterion alongside measured utility? The semi-nonnegative control scored best on language, but its second layer missed the cutoff. Keep this pilot’s decision fixed and record any proposed rule change before a future replication.

All four runs used one seed, and several repairs changed together. The results do not identify a unique root cause or establish repeatability. The 219 positive-lab tests and 52 curriculum tests passed. The pilot is paused pending review.

[Interactive results](index.html) · [Gate table](README.md) · [Protocol](../../PHASE0.md) · [Binding interventions](../phase0_binding/errors_101.md) · [Passage evidence](../phase0_evidence/README.md) · [Calibration](confidence/README.md) · [Archived models](../phase0_legacy/README.md)

The confidence diagnostic can be repeated from the experiment directory with `.venv/bin/python -B -m positive_lab.phase0_confidence` before building the interactive view. The review bundle contains the Phase 0 code and measured results. Rerunning the experiment also requires the local project, v1 data and archived checkpoints.
