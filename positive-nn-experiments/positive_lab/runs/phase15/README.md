# Phase 1.5 · Can the model change its answer when a fact changes?

**Hold replication and scaling.** Weighting the answers improved the number of individual responses. Neither intervention improved both complete v2 families and v1 passage swaps or preserved the original prose perplexity. The strongest positive result came from a separate synthetic copy experiment that broke under rewording.

[Explore all 306 families](index.html) · [Measured results and samples](LANGUAGE.md) · [Decision rules](../../PHASE15.md) · [Review with Gemini](GEMINI_REVIEW.md) · [Reproduce the checks](REPRODUCE.md)

## Primary result

All three signed ReLU language models started with the same seed-101 tensors, 922,688 parameters, 128 positions, eight layers and four heads. The original model reproduced its archived scores. The two new models saw the same shuffled 10,000,536 targets in 7,002 updates. Contrastive learning also scored 35,306 training distractors. No test split was used.

| Training | Prose PPL ↓ | Exact answers /636 | Complete v2 families /306 | Both correct v2 /366 | Both correct v1 /139 |
|---|---:|---:|---:|---:|---:|
| Ordinary loss | **14.714** | 77 | 0 | 1 | 0 |
| 10× answer loss | 15.012 | **149** | **3** | **4** | 0 |
| Family contrastive loss | 14.817 | 9 | 0 | 0 | 0 |

A family requires every variant correct through the end marker. I used four successes on each of the two gate measures as the minimum clear gain from zero and required no increase in prose perplexity. Under a more permissive +0.02-nat prose tolerance suggested by Gemini, the decision stays the same. The 10× arm adds 0.02009 nats and contrast adds 0.00701. Neither reaches four on either generation measure. Intervals in the [language comparison](LANGUAGE.md) resample validation documents with one trained seed held fixed.

## Why the apparent gain is misleading

1. **Answer weighting rewarded repetition.** In the control, 68 correct answers came from repeating one recognized candidate on every variant. That number rose to 131 with weighting. The increase of 63 accounts for most of the 72 extra hits in aggregate. All three complete successes were speaker questions.
2. **Contrastive training narrowed free generation.** The model produced “The picture.” or “The suitcase.” 244 times across 636 prompts. All nine correct answers came from repeated-candidate families. On 294 two-way families it switched correctly once and backwards nine times. [Generated answers](checks/OUTPUTS.md)
3. **Supervision is concentrated.** Answer suffixes cover 1.24% of targets. Only 0.337% are decisions that distinguish alternatives. The [training audit](audit/README.md) checked every suffix and distractor against the training stream. In a [replay of 1,750 steps per arm](checks/CLIPPING.md), gradients exceeded the cap in 87.5% and 91.3% of QA-containing batches. These observations do not establish why a method failed.
4. **Several tasks change distribution.** Just 33 of 139 v1 pairs have both answers among v2 wave-one QA labels. No model preferred both correct answers on any of those 33. The [transfer breakdown](audit/TRANSFER.md) separates those examples. The [training replay](checks/FIT.md) also finds very few complete successes on harder lessons even within the training corpus.

## How the speaker task can be solved without using the question

All 5,234 speaker training questions concern the person making a request. In the standard validation stories, substituting familiar one-token names raised the control from 0/24 to 191/192 complete variants. With other one-token names absent from training QA labels it got only 6/192. These are repeats of the same 24 underlying families. [Name substitutions](checks/NAMES.md)

We then held each passage fixed and changed the requested food in the question. On 240 familiar-name variants all three models scored zero on both questions together. The control and 10× model always repeated the requester. A role shortcut can explain high scores on this task. It cannot account for every failure on other tasks. [Question-change experiment](checks/SPEAKER.md)

## Independent experiments

* [Owner retrieval](binding/README.md) and [fully shared Q/K with partial self masking](lookup/README.md) all missed the 361/450 threshold. Five signed attention designs each solved zero complete scenes. The last model assigned 21.83% of attention to the earlier matching name in strict-past heads. That attention weight did not produce useful retrieval.
* [Balanced speakers](balanced/README.md) removes the role imbalance in a new synthetic stream. Both the two-layer and eight-layer models solved zero complete groups. A copy head on the frozen eight-layer model also solved zero. Adding learned relative weights over an explicit word-match signal solved 600/600 groups with familiar names and 594/600 with names previously seen in neutral prose only. Rewording the introduction or adding an adjective sharply reduced performance. This is a narrow positive control with a task-specific advantage.

The two language interventions, the retrieval models and the synthetic readouts have separate weights. No new seed, Semi replication, single-stream strict LM, larger width, longer context or 30M–50M job was started. The original checkpoints and corpora are intact.
