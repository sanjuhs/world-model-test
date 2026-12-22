# Standard Transformer on shuffled v1

A separate single-seed reference using the exact shuffled controls schedule. This run uses seed 101 and 10,001,748 training targets. It uses the same growing depth, early-exit loss, optimizer and phase learning rates as the shuffled custom models.

The decoder has 800,384 parameters at depth eight. Its two causal attention heads include the current token. It uses learned absolute positions, pre-LayerNorm, GELU, width 64, feedforward width 128 and no dropout. All exits share one final normalization and linear vocabulary projection. Input and output weights are untied.

| Validation targets | Count | Nats per token | Perplexity |
|---|---:|---:|---:|
| all | 256,834 | 3.892890 | 49.052 |
| prose | 102,573 | 2.979862 | 19.685 |
| exercises | 154,261 | 4.499991 | 90.016 |

These are token-weighted scores from the final exit across all four validation lessons. One seed and several architecture changes limit causal conclusions. No test data were used.

[Metrics and hashes](summary.json) · [Source](../../../standard_v2.py)
