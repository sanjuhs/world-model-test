# Track 3 · Paired-Family Decoupled Optimization & Curriculum on `corpus_v3`

Compares `shuffled_coupled`, `shuffled_decoupled`, `hard_staged`, and `smooth_curriculum` with matched model capacities, budgets, and shortcut-audited `corpus_v3` splits.

## Language, Geometry & Domain NLL

| Arm | Schedule | Seed | Steps | Strict | PPL | Seen PPL | Prose PPL | L6 Rank | Top-1 E | ΔCE L2–6 | Drone NLL | Cul NLL | Astro NLL | Time (s) |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_semi_down` | `smooth_curriculum` | 101 | 2400 | semi | **4.538** | 2.225 | 4.629 | 41.55 | 9.3% | +3.655 | **0.461** | 0.842 | 0.550 | 3037.8 |

## Counterfactual Whole-Family & Domain QA Probes

| Arm | Schedule | Seed | Bind All | Bind s1–2 | Bind s3–4 | Belief | Core | Math QA | Drone QA | Ctrl QA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_semi_down` | `smooth_curriculum` | 101 | **0/80** | 0/80 | 0/80 | **0/48** | **0/80** | 4/80 | 65/80 | 61/80 |
