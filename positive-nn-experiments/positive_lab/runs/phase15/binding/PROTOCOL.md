# Phase 1.5 · Signed ReLU binding protocol

This diagnostic uses only the mixed-length supervised owner retrieval task. The three fits are from scratch. There is no language-model training, locked evaluation or model selection here.

- **relu_signed** uses the Track C signed Transformer initialization with ReLU in place of GELU, RoPE, scaled dot-product attention, independent Q and K and independent V and O.
- **relu_cosine** uses the same signed ReLU tensors. Replace RoPE and scaled dot products with 12 times the dot product of per-head normalized Q and K plus the ALiBi bias. Use the Phase 0 normalization with 1e-6 under the square root and slopes 2 raised to the negative of four evenly spaced exponents from 1 through 8.
- **relu_hybrid** uses the cosine design with two permanently shared Q and K projections per layer. Layers 1, 3, 5 and 7 tie heads 0 and 3. Layers 2, 4, 6 and 8 tie heads 1 and 2. Every distance slope is tied in four of eight layers. Free keys retain the same initialization as in relu_cosine.

All three use causal attention including self in every head, signed residuals and output projections, RMSNorm, eight layers, width 64, four heads and a 61-token vocabulary. Values and output maps remain independent. Draw the full signed initialization before selecting free key columns. Keep all other tensors identical. The first comparison jointly changes positional encoding, normalization and score scale. The second jointly changes parameter count, initial tied key values and gradient sharing.

Use seed 101 for model and data. Repeat exactly the Phase 0.5 shuffled training stream twice, 99,900 examples and 2,097,576 real inputs per pass, batch 64 including the final partial batch. Optimize full-vocabulary answer cross-entropy only with AdamW, weight decay 0.001, gradient norm cap 1, 100-step linear warmup to 0.003 and one cosine decay to 0.00075 across 3,122 steps. Use one CPU thread per run.

The primary measure is the number of complete three-owner brief validation scenes at step 3,122. Every query must be right in both clause orders. The prior rule requires strictly more than 80%, at least 361 of 450 scenes. Report the 1,561-step checkpoint, per-prompt and middle-position accuracy, owner-name cycling, the full frame and two- and four-owner brief scenes as diagnostics. A single seed cannot establish robustness or predict language-model results.
