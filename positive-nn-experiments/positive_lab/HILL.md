# Can a nonnegative gate replace threshold subtraction?

**Exploratory protocol, fixed before starting these nine runs.** In the first language experiment, thresholded C has better fourth-stage validation loss than competitive B. But C uses a signed intermediate. The following experiment asks whether a smooth, fully nonnegative response to past activity can work with the same tied projections. This is a follow-up on the original training and validation data. It does not reopen the test split.

For each hidden feature with preactivation `z` and a moving average `m` from **previous training batches only**, use a Hill function as a gate.

    gate = z^8 / (z^8 + (m + 0.0001)^8)
    h    = z × gate

At the effective threshold this passes half of the input. At twice the threshold it passes 256/257. At half it passes 1/257. The result can be almost silent. Keeping a nonnegative value alone does not establish useful activity. The exponent is fixed at eight without a search. The mean is initialized from the first completed batch, then updated by 5% per batch as in A and C. The first forward pass uses zero for the past mean. All projections, attention scores, masks, residuals and gate values are nonnegative during prediction. Losses, optimization and diagnostic statistics are outside that constraint.

- **hill_C** keeps the nonnegative factors, shared query and key, tied value map and tied feedforward weights from C. It replaces its signed threshold with the gate.
- **linear_C** uses exactly the same factors and passes `z` unchanged. This removes gating. Attention and RMS normalization still make the overall model nonlinear.
- **hill_A** replaces A’s threshold by the same gate and retains A’s untied projections.

Run each on all 10,001,748 training tokens once at width 64 with seeds 101, 202 and 303. Match the [primary trainer](progression.py), including the same initial parameters as the corresponding A or C, growth from two through eight layers, the earlier prediction loss, batch order, optimizer and learning rate schedule. Measure training time locally and keep every seed. All three new models have 788,481 parameters at the final depth.

**Primary measurement.** Report paired changes in fourth-stage validation cross-entropy of hill_C versus C. Lower is better. Call it a repeatable practical improvement only if all three changes favor the gate and the mean reduction is at least 0.05 nats per token. Separately report comparison with linear_C, tied B and signed, and hill_A against A. Include all-stage validation perplexity, exact answers, complete groups and activity. A result that approaches C could still be useful for removing a signed operation even if it misses the improvement criterion. All evaluations are exploratory. No inference about model scale or isolated concepts follows.

The [training code](hill_lm.py) records source and checkpoint hashes. For each saved stage, replay two fixed validation minibatches, the first and last, with forward operation checks on floating tensor outputs. This samples numerical behavior. The before-and-after comparison uses pre-existing checkpoints and the same validation corpus. It is not an independent test.
