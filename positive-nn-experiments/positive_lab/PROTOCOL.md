# Smallest useful test of a nonnegative network

This is a local, supervised, word-level retrieval experiment. The original Colab language-model results and the separate next-token experiment use different data, parameterizations and loss functions. Keep conclusions separate.

## Frozen comparison after the development run

The first development run used seed 11 at width 48 with validation only. B and C succeeded on those pairs. For the primary test we freeze the same settings for every variant before running the test set. We will show every seed, including stalls.

- Train signed, A, B and C with width 48, two heads, two layers, ordinary final answer loss, 600 AdamW updates at 0.007 and 64 draws per step with replacement. Seeds are 17, 29, 41, 53 and 67. Every variant sees identical draws per seed. Save the final checkpoint, never select on test.
- Each prompt has 14 word IDs. There are 20,000 training, 2,000 validation and 2,000 test prompts. The same words occur throughout. No unordered pair of candidate nouns crosses splits. Both owners swap while the question and the two noun positions stay fixed. The model sees only the prompt and predicts one token over the full 50-word vocabulary. It gets no answer candidates, name tags, hints about roles, or scene metadata.
- The primary metric is the fraction of 1,000 test pairs where **both** unconstrained top predictions are right. A rule that always chooses the first or the last object gets zero pairs. Independent fair guesses between the two items average 25% paired. A forced two-choice score is a separate diagnostic.
- A strong run must get at least 90% of the pairs and 95% individual answers. A repeatable result requires at least four strong runs in five. Report min, median and max. This threshold defines a decision in this study, with no claim of population significance. Each split has a single phrasing and only 25 held-out test noun pairs.
- Report dead units, effective number of active units, branch failures, negative weights, and performance with every attention update or every feedforward update removed. A dense positive response can remain useless. A task solved after removing a component gives little evidence for needing that component.
- Additional settings are exploratory. Analyze scale with widths 24 and 96, and compare one layer with two. Compare intermediate supervision separately. Report changes of prompt order, distractors, and the query as stress tests. Never pool exploratory results into the primary count. Keep the original negative pilots.

## What is constrained

All four arms use learned relative-position preferences, previous-token attention excluding self except the first token, cosine attention, residual normalization and an untied shared decoder. No parameters encode a known offset for a noun or an owner. The signed model uses unconstrained matrices and ordinary ReLU. For A/B/C a projection after every step enforces nonnegative weights with normalized incoming columns, to protect against the all-zero value matrices in the original pilot. Thresholds in A and C follow a running mean during training and are frozen during evaluation. B divides squared nonnegative activations by a constant plus the group sum over eight units. A and C can have negative differences before the ReLU. B uses only nonnegative model-side real-valued scores, states, weights and outputs. Loss computation, optimizer state and gradients remain signed. C ties the Q/K factors, uses a nonnegative Gram operator for the value output, and a tied MLP with a CP derivative on a fixed support before residual normalization. Neither the causal attention map nor the complete model is a CP matrix.

These are revised architectures. Any improvement from the old pilot can also reflect the changed task, normalization, supervision and optimizer settings. No single change has yet been isolated.

## Second test with varied clauses

The independent follow-up uses 24,000 examples and five new runs per architecture with the same seeds, width, optimizer, and 1,000 updates. Each of 500 test groups has four prompts. We ask about both people in the identical scene and repeat both questions with the clauses reversed. The stress split recombines the same content into one active clause and one inventory entry. Training examples use two active clauses or two inventory entries. Report all-four success on both splits. The words and word pair partition overlap the first study, so this is a specific test of transferring layouts rather than an independent vocabulary exam.

For the answer-only experiments, A and C calibrate their thresholds across the current batch of prompts in training. No answer is part of any input. Evaluation freezes calibration. For next-token training each model must instead use only earlier batches for any threshold calibration because each later input can reveal an earlier target.
