# Does a smaller attention update help a nonnegative network?

Exploratory follow-up fixed before running new models. The noun probe found little evidence for category information surviving a change in template at the sentence end. On validation, removing the feedforward gate in C performed at least as well on average as the smooth gate. This motivates a direct test of how two nonnegative updates combine with existing information. It does not determine the cause of either result.

## Two changes

Use the saved linear_C baseline from the [gate study](HILL.md). Its tied attention computes an RMS-normalized update `a` to the state `x`. Set `u = rms(x + scale * a)`. The feedforward block produces `v = rms((u @ up) @ up.T)`, where all trainable entries are nonnegative.

| Name | Scale | New state |
|---|---:|---|
| linear_C, already trained | 1 | rms(u + 0.35 v) |
| small_C | 0.25 | rms(u + 0.35 v) |
| divide_C | 1 | rms(u / (1 + 0.35 v)) |
| both_C | 0.25 | rms(u / (1 + 0.35 v)) |

Smaller additions may preserve the input. Division permits a positive signal in one channel to reduce another without threshold subtraction. It can also reduce useful signals. Scale 0.25 is a fixed fourfold reduction with no search. These are nonnegative forward computations. Optimization, training losses and measurement permit signed values. Symmetry of a selected factor product does not imply symmetry of a whole layer.

## Comparison

Use width 64 and the same parameters, starting weights, minibatch order, early-layer predictions, learning rate, optimizer and growth schedule as linear_C for each of seeds 101, 202 and 303. Each model receives 10,001,748 targets once in stages at depths two, four, six and eight. At each checkpoint check the floating outputs of PyTorch operations in the forward pass on the first and last validation batches. All 36 new stage results are required.

**Primary endpoint** is the difference in fourth-lesson validation cross-entropy between both_C and linear_C. Require lower loss in all three pairs and an average reduction of at least 0.05 nats per token to count as a practical improvement. Report both single changes, per-seed results, full validation perplexity, prose, exercises, free exact answers and complete groups. Include the earlier signed model and the training-count bigram on identical validation targets for context. Report silent units and units with standard deviation below 0.00001. Treat these as secondary checks. A validation-only success would warrant a fresh independent comparison. No further test access is part of this study.
