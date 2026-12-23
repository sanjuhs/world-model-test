# Track 3 · Paired-Family Decoupled Optimization & Curriculum on `corpus_v3`

Compares `shuffled_coupled`, `shuffled_decoupled`, `hard_staged`, and `smooth_curriculum` with matched model capacities, budgets, and shortcut-audited `corpus_v3` splits.

## Language, Geometry & Domain NLL

| Arm | Schedule | Seed | Steps | Strict | PPL | Seen PPL | Prose PPL | L6 Rank | Top-1 E | ΔCE L2–6 | Drone NLL | Cul NLL | Astro NLL | Time (s) |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_nonneg_dualrail_cp_pgd` | `smooth_curriculum` | 101 | 2400 | yes | **4.723** | 2.702 | 4.429 | 13.39 | 45.1% | +1.117 | **0.616** | 1.097 | 0.696 | 7190.4 |
| `t2_semi_down` | `hard_staged` | 101 | 2400 | semi | **13.778** | 5.779 | 35.259 | 39.52 | 11.2% | +3.065 | **0.536** | 0.872 | 0.655 | 2926.2 |
| `t2_semi_down` | `shuffled_decoupled` | 101 | 2400 | semi | **4.442** | 2.157 | 4.343 | 41.19 | 8.1% | +3.192 | **0.449** | 0.931 | 0.541 | 2969.4 |
| `t2_semi_down` | `smooth_curriculum` | 101 | 3000 | semi | **4.887** | 2.194 | 5.157 | 43.14 | 7.9% | +3.852 | **0.474** | 0.805 | 0.547 | 3499.8 |
| `t2_semi_down` | `smooth_curriculum` | 101 | 2400 | semi | **4.538** | 2.225 | 4.629 | 41.55 | 9.3% | +3.655 | **0.461** | 0.842 | 0.550 | 3037.8 |
| `t2_semi_down` | `smooth_curriculum` | 202 | 2400 | semi | **4.278** | 2.185 | 4.297 | 41.08 | 9.7% | +3.259 | **0.453** | 0.907 | 0.536 | 2944.8 |
| `t2_semi_down` | `smooth_curriculum` | 303 | 2400 | semi | **4.582** | 2.057 | 5.048 | 40.86 | 10.5% | +3.665 | **0.478** | 0.956 | 0.524 | 2955.0 |
| `t2_semi_down` | `smooth_curriculum` | 101 | 2400 | semi | **3.779** | 2.242 | 3.527 | 37.72 | 12.2% | +3.819 | **0.491** | 0.875 | 0.559 | 2613.7 |
| `t2_signed_relu` | `smooth_curriculum` | 101 | 2400 | no | **4.689** | 2.208 | 5.212 | 40.08 | 11.2% | +2.147 | **0.444** | 0.959 | 0.550 | 2924.2 |
| `t2_signed_relu` | `smooth_curriculum` | 101 | 2400 | no | **3.876** | 2.158 | 3.668 | 33.06 | 20.1% | +2.336 | **0.471** | 0.871 | 0.547 | 2600.8 |
| `t5_dualrail_cp_divwta` | `smooth_curriculum` | 101 | 1800 | yes | **4.463** | 2.626 | 4.184 | 13.87 | 45.8% | +1.372 | **0.597** | 1.009 | 0.636 | 4897.8 |
| `t5_dualrail_cp_topk` | `smooth_curriculum` | 101 | 1800 | yes | **4.613** | 2.671 | 4.498 | 13.58 | 47.5% | +0.972 | **0.651** | 1.087 | 0.667 | 4739.0 |

## Counterfactual Whole-Family & Domain QA Probes

| Arm | Schedule | Seed | Bind All | Bind s1–2 | Bind s3–4 | Belief | Core | Math QA | Drone QA | Ctrl QA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_nonneg_dualrail_cp_pgd` | `smooth_curriculum` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 0/80 | 23/80 | 25/80 |
| `t2_semi_down` | `hard_staged` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 0/80 | 71/80 | 62/80 |
| `t2_semi_down` | `shuffled_decoupled` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 3/80 | 69/80 | 62/80 |
| `t2_semi_down` | `smooth_curriculum` | 101 | **1/80** | 1/80 | 0/80 | **8/48** | **0/80** | 0/80 | 65/80 | 73/80 |
| `t2_semi_down` | `smooth_curriculum` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 4/80 | 65/80 | 61/80 |
| `t2_semi_down` | `smooth_curriculum` | 202 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 9/80 | 74/80 | 67/80 |
| `t2_semi_down` | `smooth_curriculum` | 303 | **0/80** | 0/80 | 0/80 | **1/48** | **0/80** | 9/80 | 73/80 | 72/80 |
| `t2_semi_down` | `smooth_curriculum` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 3/80 | 74/80 | 71/80 |
| `t2_signed_relu` | `smooth_curriculum` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 9/80 | 76/80 | 74/80 |
| `t2_signed_relu` | `smooth_curriculum` | 101 | **0/80** | 0/80 | 0/80 | **1/48** | **0/80** | 0/80 | 80/80 | 73/80 |
| `t5_dualrail_cp_divwta` | `smooth_curriculum` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 6/80 | 42/80 | 33/80 |
| `t5_dualrail_cp_topk` | `smooth_curriculum` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 0/80 | 35/80 | 43/80 |
