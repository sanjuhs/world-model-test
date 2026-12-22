# Phase 1.5 · Can signed ReLU retrieve the right owner's item?

**All three planned fits solved 0 of 450 complete scenes.** For any scene, the model must name each of three owners’ items correctly in both clause orders. The gate requires at least 361 complete scenes after 3,122 updates. Every fit used seed 101. These are supervised retrieval models, separate from the language experiments.

## Planned comparisons

| Signed ReLU attention | Parameters | Scenes at 1,561 /450 | Scenes at 3,122 /450 | Answers /2,700 | Middle owner /900 |
|---|---:|---:|---:|---:|---:|
| RoPE and scaled dot product | 402,173 | 0 | 0 | 913 | 319 |
| Cosine and ALiBi | 402,173 | 0 | 0 | 900 | 295 |
| Cosine and ALiBi, alternating tied head pairs | 385,789 | 0 | 0 | 899 | 329 |

**The models usually found an item in the story and then repeated it across questions.** Each story order has three distinct correct answers. None of the models produced three distinct answers for any of the 900 ordered stories. Repeating one listed item across all three questions earns exactly 900 of 2,700 answers. The observed counts were close to that level.

| Model | Listed item /2,700 | All three items in top three /2,700 | Same answer to all queries /900 | Answer changed after name cycle /2,700 | Correct before and after /2,700 |
|---|---:|---:|---:|---:|---:|
| RoPE | 2,698 | 2,352 | 836 | 75 | 16 |
| Cosine | 2,700 | 2,517 | 876 | 45 | 7 |
| Alternating pairs | 2,700 | 1,967 | 852 | 53 | 7 |

The name cycle moves the owners among the three clauses while keeping the question fixed. Every correct answer changes. Neither attention change recovered reliable owner-specific predictions on this seed. The three models also solved zero complete scenes on the longer, familiar three-owner question frame and on four-owner questions. The cosine model solved 4 of 450 two-owner scenes. The other two solved none.

## Supplemental check on head placement

The [supplement](SUPPLEMENT.md) fixed the shared Q and K projections to heads 1 and 2 in every layer. This fit again solved **0 of 450** scenes at both checkpoints. It answered 899 of 2,700 prompts and 299 of 900 middle-owner prompts correctly. It chose a listed item on every prompt, repeated the same answer on 868 of 900 ordered stories and gave three distinct answers once. Cycling names changed 37 answers. Only six predictions were correct both before and after cycling. The fixed pair showed no gain on the primary measure.

## What the comparison covers

The original [protocol](PROTOCOL.md) fixes answer-only supervision, the full 61-token vocabulary, two identical passes over 99,900 training prompts, and the Phase 0.5 schedule. Every arm saw 199,800 examples and 4,195,152 input tokens. The first two models started from identical weights. Cosine attention changes score normalization and scale together with the positional encoding. The hybrid shares Q and K in two heads per layer, alternating heads 0 and 3 with heads 1 and 2. Sharing changes the initial values of those keys, parameter count and gradient flow. All heads retain self-attention. These results describe one seed and do not identify which architectural difference caused the failure.

## Reproduce

From `positive-nn-experiments`, run the following with the project's virtual environment. Existing checkpoints are verified and reused. The report replays every available checkpoint on the same validation rows and checks earlier scores for exact agreement.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m positive_lab.phase15_binding relu_signed relu_cosine relu_hybrid
.venv/bin/python -B -m positive_lab.phase15_binding_supplement
.venv/bin/python -B -m positive_lab.phase15_binding_report
.venv/bin/python -B -m unittest positive_lab.test_phase15_binding
```

[Detailed counts and hashes](results.json) include both checkpoints, all five validation frames, query and order changes, errors by target position and the name intervention. The tests compare the signed initialization, schedule and validation hashes with the archived Phase 0.5 run. No locked test rows were used.
