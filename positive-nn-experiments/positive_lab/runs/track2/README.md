# Track 2 · Zero-Subtraction Nonnegative Architectures on `corpus_v3`

All 6 arms use tied embeddings, ALL-ALiBi positional encoding, 6 layers, 4 heads, zero label smoothing, and identical shuffled `corpus_v3` batches (`vocab=2048`). Advance gate: **L6 rank > 15**, **top-1 energy < 35%**, **0 dead layers**, **attention ΔCE > +0.15 nats**, and **prose PPL <= 1.15× Signed ReLU**.

## Language, Geometry & Attention Utility

| Arm | Params | Strict | Overall PPL | Prose PPL | Ex. PPL | L6 Rank | Top-1 E | ΔCE L2–6 | Dead L | Eff Units | Time (s) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_semi_down` (s101) | 416,576 | semi | **4.534** | **4.822** | 6.503 | **42.23** | 10.0% | +3.369 | 0 | 7.8 | 1297.8 |
| `t2_signed_relu` (s101) | 416,576 | no | **4.594** | **4.846** | 6.506 | **40.51** | 13.6% | +1.930 | 0 | 15.3 | 1287.8 |

## Per-Domain NLL & Counterfactual Family Accuracy

| Arm | Drone NLL | Culinary NLL | Astro NLL | Binding Whole | Belief Whole | Core Whole | Binding Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t2_semi_down` (s101) | **0.456** | 0.836 | 0.527 | 0/80 | 0/48 | 0/80 | 48.8% |
| `t2_signed_relu` (s101) | **0.482** | 0.973 | 0.536 | 0/80 | 0/48 | 0/80 | 47.2% |
