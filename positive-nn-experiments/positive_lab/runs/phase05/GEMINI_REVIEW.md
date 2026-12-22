# Phase 0.5 review

**Advance Semi and the matched Transformer to a width-64 v2 pilot. Hold the width increase and the 50M run.** Semi was consistently better at predicting prose, but neither model reliably generated the answer when a fact changed. Strict language modeling and supervised retrieval have separate decisions.

## A · Prose improved in all three pairs

Each model trained on the same 10,001,748 shuffled v1 targets in 8,102 updates. Semi has signed attention and residuals with ReLU and nonnegative MLP output weights. Both models have 922,688 parameters. We reused seed 101 and trained seeds 202 and 303 from scratch. Scores come from validation only.

| Prose perplexity | Semi | Transformer | Mean paired loss difference | Relative PPL |
|---|---:|---:|---:|---:|
| v1 | 15.67 | 16.91 | −0.0763 nats | −7.35% |
| v2 before any v2 training | 20.30 | 21.98 | −0.0794 nats | −7.63% |

Perplexities are geometric means. The v2 prose advantage held in stories, dialogue and creative writing separately for each seed. Overall v1 perplexity averaged 45.03 versus 48.58. The direction of the overall v2 difference varied by seed. Three seeds share a single data order. They establish a consistent direction on these prose measurements with limited evidence about its generality.

Both models passed the revised checks on all three seeds. The revised attention check uses median VO rank and two direct interventions. It was informed by seed 101. Semi still missed the original minimum-rank criterion on seeds 101 and 303. Replacing layers 3–8 with fixed training means increased loss by 0.97–1.22 nats on Semi. Its final effective state rank ranged from 26.99 to 29.22.

**A passage helps, but the models often fail to follow the changed fact.** Intact passages raised exact accuracy on 2,909 questions by an average of 2.76 percentage points for Semi and 2.22 for Transformer. On 139 matched pairs requiring both different answers, Semi solved 1, 3 and 2 per seed. Transformer solved 2, 3 and 6. Neither model generated every correct answer in any of the 306 matched v2 families in any seed. A model can benefit from topic words or plausible answer names while missing their relationships.

**Activity is concentrated. Selective causal control remains unproven.** Semi averaged 12.88 effective contributors per layer out of 256 versus 47.64 for Transformer. Its mean positive activation rates in layers 2–7 were 1.89%, 2.05%, 2.46%, 2.58%, 3.17% and 4.26%. The final-layer noun selectivity score was higher for Semi in every seed, averaging 0.200 versus 0.098. But removing the four selected units slightly improved target loss on Semi in every seed. After subtracting the matched-control effect, mean category specificity was −0.0084 nats for Semi and +0.0042 for Transformer. No Semi category was positive on all three seeds. The analysis changes activation and output constraints together. A future ReLU control with unconstrained output weights would help isolate the effect of the sign constraint.

## B · Smoothing did most of the work

Six new fits and two seed-101 baselines crossed a trainable log-count bias versus a frozen zero bias with 0% versus 3% training label smoothing. The four frozen vectors stayed exactly zero. All validation losses are ordinary cross-entropy. Within each architecture the non-bias initialization, optimizer schedule and order of examples matched.

| Strict model | v1 overall / prose PPL | v2 overall / prose PPL | L8 rank | Failed checks |
|---|---:|---:|---:|---|
| Asymmetric, log, 0% | 147.49 / 37.20 | 176.76 / 49.77 | 8.26 | Language, context, passage |
| Asymmetric, zero, 3% | 68.13 / 32.71 | 114.87 / 43.72 | 7.68 | Language, context, passage |
| Asymmetric, log, 3% | 70.26 / 32.35 | 110.63 / 43.54 | 5.92 | Language, context |
| CP, log, 0% | 144.91 / 42.59 | 182.92 / 56.80 | 6.22 | Language, attention, context, passage |
| CP, zero, 3% | 72.01 / 38.34 | 123.77 / 51.03 | 5.93 | Language, attention, context |
| CP, log, 3% | 77.12 / 37.99 | 119.84 / 50.90 | 5.01 | Language, context, passage |

Averaging over the other factor, 3% smoothing cut v1 loss by 0.622 nats for asymmetric and 0.536 for CP. Freezing bias cut loss by only 0.150 and 0.163. Positive interactions of 0.239 and 0.190 nats mean the benefit of freezing shrank when smoothing was already present. Zero bias plus smoothing won on overall v1 for both models. With smoothing, the learned bias gave slightly better prose and better overall v2 loss for both. These are single-seed results. They do not establish a bias bug.

**Most exercise targets belong to the prompt.** The asymmetric model's prompt loss fell from 6.155 to 4.870 nats with frozen zero and smoothing, and its answer loss fell from 3.780 to 3.315. That change accounts for a large decrease in exercise perplexity, from 368.59 to 110.97. But the model generated 90 of 2,909 matched answers correctly with intact passages and exactly 90 with shuffled passages. CP with the same settings got 160 versus 159. Large improvements in likelihood can coexist with little sensitivity to the facts.

**Every strict run failed both language and state/context.** The v1 thresholds are below 55 overall, below 30 on prose, and final rank above 10. Final ranks stayed between 5.01 and 8.26. All strict models paid a cost when deep attention was replaced with fixed training means. Low rank remains an important diagnostic. These observations cannot identify residual geometry as the cause of the remaining prose gap.

## C · Q/K sharing is the strongest retrieval lead

All eight independent models trained for 3,122 updates on the same 99,900 examples twice. The strict attention factors used density 0.05 and a shared initial tensor bank. The validation rule required at least 361 of 450 scenes correct on all six questions.

| Q/K | Free V/O | Tied V/O |
|---|---:|---:|
| Free | 275 | 154 |
| Tied | **437** | **416** |

The one-tie comparison controls parameter count at 238,270. Q/K only solved 437 scenes against 154 for V/O only. The Q/K-only model also solved 421 scenes when required to get every answer correct before and after cycling owners, and 372 four-owner scenes. Tying Q/K on heads 0 and 3 gave 13 scenes, while heads 1 and 2 gave 189. The two signed-backbone controls both solved zero full scenes. The longer schedule alone did not rescue them. Replaying the final checkpoints with a different batch size reproduced every primary count.

Only the two fully Q/K-tied designs cleared the threshold. This result concerns a separate supervised retrieval task with 61 words. Tying also changes initial similarity and optimization. The single-seed screen cannot show that hard sharing is necessary or that the result transfers to a language model.

## Suggested next decision

1. Compare Semi and Transformer from scratch at width 64 on v2 wave one, with the same 10,000,536 targets, eight layers, four heads, 128 context and paired seeds. Keep prose loss as the primary comparison. Track full-family generation, answer-only loss and matched passage effects alongside it. Holding context fixed isolates the corpus change. A later context experiment can address longer stories.
2. For strict research, replicate the smoothed asymmetric arms and Q/K-only retrieval across new seeds before spending more on width. An untied arm initialized with K equal to Q would separate initial similarity from continued sharing. A Q/K-only language model would test transfer directly.
3. Keep width 128 with eight heads as the later comparison if warranted. Semi would have 2,627,712 parameters at that width. Do not move directly to 50M or make a comprehension or steering claim from these results.

[Interactive view](index.html) · [All tables and gates](README.md) · [Fixed protocol](../../PHASE05.md) · [Rerun guide](REPRODUCE.md) · [Full retrieval diagnostics](binding/README.md) · [Feature audit](features/README.md)
