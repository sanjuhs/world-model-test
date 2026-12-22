# Phase 1.5 · Full Q/K sharing and partial self masking

**The follow-up solved 0 of 450 complete three-owner scenes.** The gate requires at least 361. This single seed-101 fit followed the [lookup protocol](LOOKUP.md) after the [signed hybrids](../binding/README.md) also scored zero. It used the same 3,122 steps, examples, optimizer and schedule, with all 32 head projections permanently sharing Q and K. In every layer, heads 1 and 3 could read only earlier tokens after the first position.

## Retrieval

| Step | Scenes /450 | Answers /2,700 | Middle owner /900 | Listed item /2,700 | Same answer to all queries /900 | Correct before and after name cycle /2,700 |
|---|---:|---:|---:|---:|---:|---:|
| 1,561 | 0 | 581 | 192 | 1,721 | 733 | 19 |
| 3,122 | 0 | 818 | 283 | 2,386 | 751 | 35 |

At the final checkpoint the model gave three distinct answers in just 2 of 900 ordered stories. Permuting the owners in the story changed the prediction for 284 of 2,700 prompts, even though every correct answer changed. Both signed hybrids selected listed items on all 2,700 prompts. This model selected an item outside the story 314 times. It solved 6 of 450 two-owner scenes and zero on both the longer three-owner frame and the four-owner frame.

## How much attention went to the current token?

The signed hybrids gave self more weight in shared heads than in free heads. Yet the mean at the final query was only about 16% in either hybrid's shared heads. In the new model the heads still allowed to attend to self averaged **65.42%** there. The heads forced to look back averaged 21.83% on the earlier occurrence of the queried owner. These weights alone cannot tell us what information reached the answer.

| Model and heads | Self across tokens | Self at query | Self at layer 8 query | Query to earlier matching name | Query to correct noun | Queries with over half on self |
|---|---:|---:|---:|---:|---:|---:|
| Cosine, free | 16.12% | 7.25% | 10.30% | 1.47% | 16.42% | 5.50% |
| Alternating pairs, shared | 24.84% | 16.06% | 8.58% | 3.02% | 2.92% | 0.07% |
| Alternating pairs, free | 16.06% | 4.32% | 3.81% | 1.23% | 13.19% | 2.27% |
| Fixed pair, shared | 27.92% | 16.15% | 17.89% | 4.33% | 3.05% | 3.20% |
| Fixed pair, free | 20.12% | 4.50% | 1.50% | 1.02% | 11.20% | 2.51% |
| Full sharing, self visible | 55.04% | 65.42% | 63.38% | 7.91% | 1.71% | 57.24% |
| Full sharing, past only | 0.00% | 0.00% | 0.00% | 21.83% | 7.71% | 0.00% |

All rows use the final training checkpoint and the same 2,700 brief validation prompts. The query is the last input token, which supplies the answer logits. The first column averages 56,700 real positions per head per layer, excluding padding and the first token where every head must attend to self. Other columns use the query alone. Each two-head group covers 43,200 query observations over eight layers or 5,400 in layer 8. The all-free row covers twice as many. These observations share prompts and are dependent.

Attention weights were reconstructed from the actual layer inputs and trained projections. Recomputed attention updates after the output projection matched the forward pass within 0.000075 maximum absolute error. [Per-head measurements](attention.json) include counts and errors. The fixed-pair and mixed-mask groups each use distinct ALiBi slopes. The alternating design balances each slope across groups over eight layers.

## Scope and verification

This is a signed ReLU model with 369,405 parameters. Its cosine score, ALiBi slopes and mask follow the strict Q/K-only attention rule. Signed projections, residuals, normalization and MLP still differ from the earlier strict backbone. The follow-up changed the number of shared heads and the self mask together, including a change to starting key values and parameter count. This result does not isolate the effect of either change or establish what would happen at other seeds.

From `positive-nn-experiments`, with the original binding checkpoints available, replay the checks and [scores](results.json) using the following commands. The training command verifies and reuses existing checkpoints.

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m positive_lab.phase15_binding_lookup
.venv/bin/python -B -m positive_lab.phase15_binding_attention --previous-only
.venv/bin/python -B -m positive_lab.phase15_binding_attention
.venv/bin/python -B -m positive_lab.phase15_binding_lookup_report
.venv/bin/python -B -m unittest positive_lab.test_phase15_binding positive_lab.test_phase15_binding_lookup
```
