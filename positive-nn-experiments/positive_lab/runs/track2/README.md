# Track 2 · Zero-Subtraction Nonnegative Architectures on `corpus_v3`

All arms use tied embeddings, ALL-ALiBi positional encoding (except `phase0` controls), 6 layers, 4 heads, and identical shuffled `corpus_v3` batches (`vocab=2048`). Advance gate: **L6 rank > 15**, **top-1 energy < 35%**, **0 dead layers**, **attention ΔCE > +0.15 nats**, and **prose PPL <= 1.15× Signed ReLU**.

> **Interpretation note:** Uncentered positive-cone rank (`L6 Rank`) includes the nonnegative mean offset. Centered rank (`Cen Rank`: `30.6–31.8` on DualRail PGD) and opponent-difference rank (`Diff Rank`: `20.4–21.4`) confirm positive-cone rank collapse is broken. `Seen PPL` removes the unseen-token smoothing confounder (`t2_nonneg_dualrail_cp_pgd`: `2.274`, just `1.06×` `t2_signed_relu`: `2.145`, while drastically lowering unseen-token NLL via `smoothing=0.03` and capped temperature).

## Language, Geometry & Attention Utility

| Arm | Params | Strict | Smooth | Overall PPL | Seen PPL | Unseen Tok | Prose PPL | Ex. PPL | L6 Rank | Cen Rank | Diff Rank | Top-1 E | ΔCE L2–6 | Dead L | Eff Units | Time (s) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_nonneg_divgate_pgd` (s101) | 612,353 | yes | 0.03 | **5.511** | 3.184 | 11141 | **5.211** | 8.541 | **7.48** | 24.66 | — | 58.3% | +0.348 | 0 | 72.7 | 2378.9 |
| `t2_nonneg_divgate` (s101) | 612,353 | yes | 0.00 | **94.887** | 15.652 | 11141 | **75.094** | 204.445 | **1.57** | 8.01 | — | 91.9% | +0.035 | 0 | 191.4 | 2470.4 |
| `t2_nonneg_dualrail_cp_pgd` (s101) | 443,457 | yes | 0.03 | **3.994** | 2.274 | 11141 | **3.628** | 5.746 | **12.71** | 30.56 | 20.36 | 45.8% | +1.107 | 0 | 185.0 | 3328.3 |
| `t2_nonneg_dualrail_pgd` (s101) | 457,281 | yes | 0.03 | **4.479** | 2.651 | 11141 | **4.341** | 6.384 | **13.05** | 31.76 | 21.37 | 45.6% | +0.836 | 0 | 187.4 | 3300.8 |
| `t2_nonneg_phase0` (s101) | 305,921 | yes | 0.00 | **114.917** | 5.076 | 11141 | **120.378** | 595.886 | **8.56** | 15.05 | — | 46.0% | +2.344 | 0 | 85.2 | 1764.7 |
| `t2_nonneg_phase0_s3` (s101) | 305,921 | yes | 0.03 | **5.466** | 3.331 | 11141 | **4.896** | 8.847 | **10.48** | 18.90 | — | 43.2% | +1.427 | 0 | 77.2 | 1841.1 |
| `t2_semi_down` (s101) | 416,576 | semi | 0.00 | **4.534** | 2.115 | 11141 | **4.822** | 6.503 | **42.23** | 44.32 | — | 10.0% | +3.369 | 0 | 7.8 | 1297.8 |
| `t2_signed_relu` (s101) | 416,576 | no | 0.00 | **4.594** | 2.145 | 11141 | **4.846** | 6.506 | **40.51** | 45.23 | — | 13.6% | +1.930 | 0 | 15.3 | 1287.8 |

## Per-Domain NLL & Counterfactual Family Accuracy

| Arm | Drone NLL | Culinary NLL | Astro NLL | Binding Whole | Belief Whole | Core Whole | Binding Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t2_nonneg_divgate_pgd` (s101) | **0.651** | 1.164 | 0.663 | 0/80 | 0/48 | 0/80 | 3.1% |
| `t2_nonneg_divgate` (s101) | **3.238** | 3.258 | 3.104 | 0/80 | 0/48 | 0/80 | 0.0% |
| `t2_nonneg_dualrail_cp_pgd` (s101) | **0.596** | 0.995 | 0.640 | 0/80 | 0/48 | 0/80 | 2.5% |
| `t2_nonneg_dualrail_pgd` (s101) | **0.609** | 1.037 | 0.659 | 0/80 | 0/48 | 0/80 | 31.2% |
| `t2_nonneg_phase0` (s101) | **0.770** | 1.374 | 0.631 | 0/80 | 0/48 | 0/80 | 1.9% |
| `t2_nonneg_phase0_s3` (s101) | **0.683** | 1.073 | 0.662 | 0/80 | 0/48 | 0/80 | 2.5% |
| `t2_semi_down` (s101) | **0.456** | 0.836 | 0.527 | 0/80 | 0/48 | 0/80 | 48.8% |
| `t2_signed_relu` (s101) | **0.482** | 0.973 | 0.536 | 0/80 | 0/48 | 0/80 | 47.2% |

## Track 1C-v2 Padded Speakers Stress Check (Strict Zero-Subtraction Arms)

| Arm | Steps | Fam /400 | New /400 | OOD /400 | Nonce /400 | Fam Rank | OOD Rank | New Rank | Nonce Rank | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_nonneg_dualrail_cp_pgd` (s101) | 4000 | 1 | 0 | 0 | 0 | 7.06 | 6.09 | 1.83 | 1.66 | 2456.3 |
