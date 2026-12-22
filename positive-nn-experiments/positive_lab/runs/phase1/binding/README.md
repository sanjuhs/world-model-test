# Phase 1 · Owner retrieval controls

Seed 101, width 64, four heads, eight layers. The primary test requires all six answers in a three-owner scene, including the reversed clause order. A pass requires at least **361 of 450** validation scenes after 3,122 updates.

## Results

| Training choice | Half /450 | Final /450 | Answers /2700 | Middle /900 | Changed /2700 | Both /2700 | Four /450 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Separate starts | 168 | 275 | 2410 | 769 | 2479 | 2212 | 131 | Fail |
| Equal starts, then separate | 0 | 0 | 874 | 292 | 6 | 0 | 0 | Fail |
| Permanent sharing | 395 | 437 | 2687 | 889 | 2687 | 2671 | 372 | Pass |
| Semi, answer only | 0 | 0 | 902 | 319 | 56 | 5 | 0 | Fail |
| Semi, answer + prompt | 0 | 0 | 901 | 307 | 17 | 8 | 0 | Fail |

We cycle names in the facts while holding the question fixed. Every correct answer changes. “Changed” counts predictions that changed. “Both” requires the right answer before and after. Four owners exceed the training range.

## What changed

**Strict attention.** Equal initialization solved 0/450 scenes, a change of -275 from independent starts. Permanent sharing changed this by +437 scenes. Initial logits matched exactly for the latter two on the first training batch and a vocabulary sweep. The copied keys occupied separate storage and diverged from queries in all eight layers after one step. Both independent models have 271,038 parameters. Sharing uses 238,270.

**Semi.** Adding prompt prediction changed scene count from 0 to 0 and three-owner answer cross-entropy from 1.462 to 1.750 nats. Both runs use the same RoPE model and initial weights. The new loss adds 0.25 times mean prompt next-token loss to mean answer loss. It scores 3,995,352 real prompt transitions over two passes, excluding padding and the final answer. The comparison tests that coefficient on one seed. It cannot establish a particular optimization mechanism.

## Reproduction

The three original rows were replayed from [Phase 0.5](../../phase05/binding/README.md). The two new runs use the same shuffled 99,900 examples twice, optimizer, schedule and validation scenes. These are supervised models trained separately from the language models.

From `positive-nn-experiments` run

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m unittest positive_lab.test_phase1_binding
.venv/bin/python -Bu -m positive_lab.phase1_binding qk_init
.venv/bin/python -Bu -m positive_lab.phase1_binding semi_prompt
.venv/bin/python -Bu -m positive_lab.phase1_binding_report --recompute
```

[Protocol](PROTOCOL.md) · [Metrics and hashes](results.json) · [Training](../../../phase1_binding.py) · [Scoring](../../../phase1_binding_report.py)
