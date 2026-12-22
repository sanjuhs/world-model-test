# Variable-length owner retrieval

Phase 0 requires **at least 361 of 450 scenes** (>80%) on the three-owner
validation set with mixed clause lengths and the unseen question “item handled
by NAME”. Each scene requires six correct answers, one for each owner in
each of two clause orders. All 61 words compete for every answer. The other
question forms and owner counts are diagnostics.

Each model starts from scratch with eight layers, width 64 and four heads.
This measures whether the architecture can learn a supervised lookup from
examples. The language models are trained separately. Only a fully nonnegative
arm passing the language checks can qualify for scaling.

## Seed 101 results

No arm passed. The CP model came closest, 52 complete scenes short. All
scene counts use the brief question. Only the three-owner column counts
toward the gate.

| Checkpoint record | Two owners | Three owners | Four owners | Three-owner answers |
|---|---:|---:|---:|---:|
| [Nonnegative CP](nonneg_cp_101.json) | 438/450 | 309/450 | 124/450 | 2,525/2,700 |
| [Nonnegative asymmetric](nonneg_asym_101.json) | 15/450 | 1/450 | 0/450 | 916/2,700 |
| [Transformer](true_transformer_101.json) | 0/450 | 0/450 | 0/450 | 893/2,700 |
| [Semi-nonnegative](semi_nonnegative_101.json) | 0/450 | 0/450 | 0/450 | 895/2,700 |

The Transformer and semi-nonnegative controls gave one answer to all three
owners in 92.44% and 90.11% of fixed-order groups respectively. These
results describe one shared training schedule and seed. They cannot establish
a general ranking of architectures.

## Why the nonnegative arms missed the threshold

The asymmetric model selected a listed item on every question. Its three
highest-ranked words were precisely the three listed objects on **2,700
of 2,700** prompts. When we cycled only the names in the facts, the correct
answer changed every time. The model changed its prediction only **21 times**.
It could recall the items but rarely tracked who had which one.

The CP model answered **2,525 of 2,700** individual questions correctly
(93.52%). It solved **309 of 450** complete scenes (68.67%). Of the
141 missed scenes, 108 had one error, 32 had two and one had three.
After cycling the names, the model changed 93.15% of its answers. It
answered both assignments correctly on 87.67% of prompts.

The middle clause accounted for 107 of 175 CP mistakes. Each of these cells
shows errors among 300 prompts. The middle position had the most errors
at every distance.

| Target position | Owner to item, 3 tokens | 4 tokens | 5 tokens | Total |
|---|---:|---:|---:|---:|
| First | 14 | 3 | 13 | 30 |
| Middle | 40 | 35 | 32 | 107 |
| Last | 18 | 15 | 5 | 38 |

Across all five question forms the CP model solved 309–313 three-owner
scenes. Owner count and prompt length vary together. These breakdowns
describe where this seed struggles and do not isolate the cause.

[Query, reversal and owner interventions](errors_101.md) ·
[Detailed counts](errors_101.json)

## Protocol

Seed 101 fixes both initialization and the common training order. Each arm
sees the same 99,900 mixed examples once, totaling 2,097,576 input tokens.
The training questions have 5–7 words and the stories have two or three
owners. Each validation story includes a noun pair reserved from training.
Four owners exceed the training range. The runner reads only training and
validation examples and scores the final update.

The [original comparison](../../VARIED.md) used two layers, width 48, a
different optimizer schedule and five other seeds. Treat these results as
a new single-seed screen. They use the same [data generator and scoring
rule](../../VARIED_DATA.md) with a different held-out partition.

The [runner](../../phase0_binding.py) uses 1,561 AdamW steps with batch
size 64, weight decay 0.001 and gradient clipping at 1. The learning rate
ramps to 0.003 over 100 updates and decays by cosine to 0.00075. All
models use their [Phase 0 position encoding](../../phase0_model.py).
No model receives a learned distance table, noun candidates or owner tags.

## Reproduction

From `positive-nn-experiments` run

```sh
.venv/bin/python -B -m unittest positive_lab.test_phase0_binding
.venv/bin/python -Bu -m positive_lab.phase0_binding --seed 101
.venv/bin/python -Bu -m positive_lab.phase0_binding_errors --seed 101
```

The runner checks existing checkpoints against their recorded source, data
and weight hashes. The JSON files include all 15 owner-count and question
combinations. The primary score is `scores["3"]["brief"]["scenes"] / 450`.
