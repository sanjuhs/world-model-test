# Phase 0.5 · Who owns which item?

The binding screen uses 450 three-owner scenes and the unseen question “item handled by NAME”. A scene needs **six correct answers** across the three names and both clause orders. Passing requires **361 or more scenes** after the second pass. The first pass is a secondary measurement on the same cosine schedule.

[Validation counts and hashes](results.json) · [Training](../../../phase05_binding.py) · [Scoring](../../../phase05_binding_report.py)

## Results

The model tying queries and keys while keeping values and output independent achieved the highest score, **437/450 scenes (97.11%)**. It answered 2,687 of 2,700 questions correctly. Eleven of the 13 mistakes concerned the middle owner. Both models with QK tied in every head passed the retrieval screen. Neither hybrid passed.

| Model | Halfway /450 | Final /450 | Answers /2,700 | Middle /900 | Both assignments /2,700 | Four owners /450 |
|---|---:|---:|---:|---:|---:|---:|
| Neither tie | 168 | 275 | 2410 | 769 | 2212 | 131 |
| QK only | 395 | 437 | 2687 | 889 | 2671 | 372 |
| VO only | 0 | 154 | 2096 | 644 | 1673 | 23 |
| Both ties | 287 | 416 | 2665 | 882 | 2634 | 338 |
| Hybrid 0, 3 | 0 | 13 | 1615 | 461 | 1037 | 0 |
| Hybrid 1, 2 | 0 | 189 | 2212 | 682 | 1912 | 45 |
| Transformer | 0 | 0 | 906 | 300 | 17 | 0 |
| Semi-nonnegative | 0 | 0 | 902 | 319 | 5 | 0 |

“Both assignments” counts questions answered correctly before and after cycling names. The QK-only model got every answer right under both assignments in **421/450 scenes**, requiring 12 correct predictions per scene. The model tying both paths did so in **395/450**. The four-owner column requires eight correct answers per scene.

## What the two ties changed

The **QK-only** and **VO-only** models have identical parameter counts
(238,270). The first solved **437 scenes** and the second solved **154**.
Sharing queries and keys helped at both settings of the value and output
matrices. Sharing the value and output matrices reduced the number of solved
scenes at both settings of the query and key matrices.

| Scenes solved out of 450 | Separate V and O | Tied V and O | Change from tying VO |
|---|---:|---:|---:|
| Separate Q and K | 275 | 154 | −26.89 pp |
| Tied Q and K | 437 | 416 | −4.67 pp |
| Change from tying QK | +36.00 pp | +58.22 pp | +22.22 pp interaction |

Changes are in percentage points. The interaction is the difference between
the two QK changes. This single seed does not separate the effect of sharing
weights during optimization from the initial similarity of queries and keys.

## Design

Eight fresh models use width 64, eight layers, four heads and the full 61-word output vocabulary. The strict models cross two choices. QK tying uses the same matrix for queries and keys. VO tying reuses the value matrix transposed on output. Free keys and output factors start independently. All strict models share one named bank of initial tensors, including the MLPs, embeddings and gates. Attention factors use density 0.05. Both free and tied output factors receive the same column normalization before transposition. Tying changes the starting function, optimization and parameter count together.

The two hybrids keep VO free. One ties QK on heads 0 and 3, the other on 1 and 2. Each pair includes a head that can attend to itself and a head restricted to earlier tokens. Swapping the pairs also varies their distance slopes. The Transformer and semi-nonnegative controls use their original Phase 0 RoPE blocks.

## Training and validation

Seed 101 fixes initialization and the same shuffled order of 99,900 mixed-length training examples. Both passes replay that order, for 199,800 prompts, 4,195,152 input tokens and 3,122 AdamW updates. Each batch has 64 prompts except the last in each pass. The learning rate warms up for 100 steps to 0.003 and decays continuously to 0.00075. Weight decay is 0.001 and gradients are clipped at 1.

Every measurement uses validation scenes with reserved item pairs. Cycling just the names in the facts changes every correct answer while preserving the question, items and positions. We also measure familiar wording, two owners and four owners. Training includes two or three owners. Four owners also increase prompt length.

These are single-seed supervised retrieval models. They start independently of the language models and cannot establish a language-model gate pass.

## Reproduction

From `positive-nn-experiments` run

```sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m unittest positive_lab.test_phase05_binding
.venv/bin/python -Bu -m positive_lab.phase05_binding qk_only nonneg_asym hybrid_03 true_transformer
.venv/bin/python -Bu -m positive_lab.phase05_binding nonneg_cp vo_only hybrid_12 semi_nonnegative
.venv/bin/python -Bu -m positive_lab.phase05_binding_report --recompute
```

The two training commands can run concurrently. Existing checkpoints are verified before reuse. The scoring command replays saved weights. The JSON field `complete` is true only when all eight final checkpoints have been scored.
