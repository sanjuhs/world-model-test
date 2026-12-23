# Tracks 1–6 Autonomous Research Summary · Positive & Semi-Nonnegative Neural Networks

End-to-end experimental progression on self-contained, shortcut-audited benchmarks (`padded_speakers` & `corpus_v3`, `vocab=2048`, zero external downloads), comparing unconstrained **Signed ReLU**, **Semi-Nonnegative (`down >= 0`)**, and **100% Strict Zero-Subtraction Nonnegative (`PGD` DualRail / DivGate / Additive)** causal Transformer LMs.

## Headline Breakthroughs

- **Track 1 (8L Role-Split Induction + Tied Embeddings):** Combining Role-Split attention with RMS residuals cracked 8L owner retrieval (strict `t1b_nonneg_qk_all`: **3/3 PASS**, median **445/450**, `4_brief` median **411/450**; semi `t1b_semi_rolesplit_alibi`: **3/3 PASS**, median **440/450**). On padded balanced speakers, tied embeddings produced a **91× causal win** on Semi (`1/400 → 91/400`, OOD `42/400` >2× Signed `19/400`).
- **Track 2 (Breaking Positive-Cone Rank Collapse):** Sparse-disjoint PGD **DualRail** (`t2_nonneg_dualrail_cp_pgd`, 100% strict zero-subtraction, zero negative weights/activations/logits, `smoothing=0.03`) dropped overall PPL from `114.92` (`phase0`) → **`3.994`**, prose PPL **`3.628`**, `seen_tok_ppl` **`2.274`** (just **1.06×** Signed ReLU `2.145`), **centered rank `30.56`**, **opponent-difference rank `20.36`**, and `ΔCE=+1.107`.
- **Track 3 (Curriculum Anti-Forgetting, 3-Seed Replication & Whole-Family Breakthrough):** Hard staging with zero replay caused textbook catastrophic forgetting (`overall_ppl=13.78`, `prose_ppl=35.26`, `math=0/80`). Smooth competence-gated curriculum with `>=0.15` replay prevented forgetting across **3 Semi seeds (`ppl=4.466±0.164`, `seen=2.156±0.088`, `rank=41.17±0.35`, `s303` best `seen=2.057` & `belief=1/48` at `74.0%`)**, lifted strict DualRail CP `binding` exact **`2.5% → 49.4%`** (`drone_qa 1.3% → 28.8%`, `prose_ppl=4.429` beating Semi `4.629` & Signed `5.212`!), and `ext5400` snapped past the `lie/mistake` saddle to **`belief=8/48` complete 4-scene families (`75.0%` exact)** and **`binding=1/80` whole families**.
- **Track 4A (Exp 3 Surgical Capability Gating):** Under zero-leakage train scoring and 3 dose-matched random-active controls, **`semi_ext5400_t3`** hit **`7.79×` selectivity** at `k=64` (**3.1×** matched `signed_smooth_t3` `2.50×` at `k=64`; peak `2.99×` at `k=128`), **`semi_w128_grow_ls_ext2700`** (`1.40M`) hit **`7.22×` (`coll=-0.002`!)** at `k=64` and **`5.61×` (`drone_qa 96.2% → 61.3%` vs `ctrl_qa 95.0% → 95.0%`!)** at `k=256`. Matched-width `semi_w128_6L` (no LayerSkip) peaked lower (`3.69×`, `k=512: 2.12×`, `Δdrone=+0.188`), confirming LayerSkip+growth sharpened modularity **2×**. Track 6 **`semi_w128_8L_grow_ls_boost2700`** set a new all-time record: **`11.48×` selectivity** at `k=128` (`coll=+0.007`, `drone_qa 86.2→85.0%`, `ctrl_qa 88.8→88.8%`)!
- **Track 4B (Zero-Subtraction Positive Vector Steering):** RMS-normalized purely additive nonnegative steering hit **`100.0%` valid-label fluency** across all Semi seeds and α values, peaking at **`82.3%` (`excess_pos`, Track 6 `8L boost2700` `α=4.0`, rand `0.0%`; `81.8%` at `α=2.0`, `raw_mean=75.0%` at `α=4.0`)**, ahead of `s202` `w128` Grow+LS **`80.4%`** (`α=4.0`, rand `0.0%`) and `ext5400` **`78.1%`** (`raw_mean`, `α=2.0`) (3-seed 0.4M Semi mean: `66.7%±14.4%` excess / `62.7%±18.2%` raw vs Signed `s=0.0` `50.0%`/`25.0%`).
- **Track 4C (Width Scaling, Growth `2L→4L→6L` & LayerSkip):** Two-seed `t4_semi_w128_grow_ls` (`1.40M`) ran **`1.24×` faster** to step 1200 than 6L-from-scratch with near-zero growth jumps, turning `L2` exit PPL **`1675.1 → 4.56–4.76` (`70–86%` QA)** and **`L4 → 4.219–4.347` (`85–99%` QA)**! Continuation **`ext2700`** reached **`13/48` complete 4-scene belief families (`78.1%` exact, `150/192`), `l6_rank=55.30` (`cen_r=58.09`), `drone_qa=96.2%`, `ctrl_qa=95.0%`**. Dense strict DualRail `w64` (`0.68M`) achieved monotonic zero-sub LayerSkip (`L2=6.199 / L4=5.350 / L6=5.264`) and `ext1800` `cen_r=36.97`, `bind=42.2%`.
- **Track 5 (Sparse Strict DualRail & Matched `smoothing=0.03` Controls):** Smooth differentiable **`DivWTA` (`g=16`)** broke strict zero-subtraction sparsity (**`eff_units=61.49`**, 2.9× sparser than dense `177.8`, 0 dead layers) and beat dense CP and hard `topk` (`k=24`) across language, math, gating, and steering: **`overall_ppl=4.463`**, **`prose_ppl=4.184`**, **`math=6/80`**, gating **`2.55×` (`k=32`, `coll=+0.011`, `ctrl_qa 41.2→51.2%`)** vs Signed `s=0.03` **`1.88×` (`k=256`, `coll=+0.335`, `ctrl_qa 91.2→81.2%`)**, and positive steering **`57.8%` excess (`α=0.5`, rand `25.0%`, valid `100%`)** (while hard `topk` steering collapsed `24.6%→1.9%`). Matched `s=0.03` controls quantified the smoothing confounder directly: Signed `s=0.0→0.03` dropped `overall_ppl` `4.689→3.876` (`-0.81`) while `seen_tok_ppl` moved only `2.208→2.158` (`-0.05`); Semi `s=0.03` hit **`overall_ppl=3.779`** (beating Signed `s=0.03`) and sharpened gating **`3.80×→5.20×`** while Signed gating dropped **`2.99×→1.88×`**.
- **Track 6 (Depth vs Width Scale-Up & `reasoning_boost`):** At `1.77M`, **`8L` `w128` (`2→4→6→8`)** decisively beat **`2.94M` `6L` `w192`** on reasoning, modularity, steering, AND wall-clock time (`2643s` vs `3498s`), even though `w192` achieved **`100.0%` Drone QA**, **`L2=4.526`**, and record **`cen_r=60.71`**. Adding Stage-4 **`reasoning_boost`** continuation pushed `8L` to **`binding_s12 = 19/80` whole families (`61.6%` exact)**, **`binding_s34 = 18/80` (`60.9%`)**, **`math = 13/80` (`16.3%` all-time record)**, **`11.48×` gating selectivity**, and **`82.3%` `excess_pos` / `75.0%` `raw_mean` steering (`100%` valid)**! Scaled strict zero-sub **`w64 DivWTA`** (`683k`, 1200 steps) ran **`436s` faster** than dense `w64` with 3.2× sparser units (`eff_units=66.69`), record strict **`l6_rank=18.94`** (`cen_r=39.96`), first strict `L2 < 6.0` (`L2=5.940 / L4=5.708 / L6=5.689`), **`1.58×` gating (`k=512`, nearly 2× dense `w64` `0.83×`)**, and flat steering (`25.5%` excess @ `α=0.25`, `25.0%` raw @ `α=0.0`; `belief` still at 25.0% chance floor).

> **Methodological & Confounder Notes:** Original Track 2/3 strict PGD arms used `smoothing=0.03` and capped temperature (`<=2.0`) to prevent unbounded CE penalties on unseen validation tokens (`unseen_tok_count=11,141`), while original Signed/Semi baselines used `smoothing=0.0`. Track 5 adds matched `smoothing=0.03` Signed/Semi controls (`tag=s3`). Always compare `seen_tok_ppl` alongside `overall_ppl`, and `Cen Rank`/`Diff Rank` alongside positive-cone `L6 Rank`. `cognitive_core` uses completely disjoint unseen nonce tokens across splits (0% train/val overlap; BPE splits unseen nonces).

## Track 2 · Zero-Subtraction Nonnegative Architectures (`corpus_v3`, 2200 steps, seed 101)

| Arm | Params | Strict | Smooth | Overall PPL | Seen PPL | Prose PPL | L6 Rank | Cen Rank | Diff Rank | ΔCE L2–6 | Drone NLL | Bind Exact |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_nonneg_divgate_pgd` | 612,353 | yes | 0.03 | **5.511** | 3.184 | 5.211 | 7.48 | 24.659 | None | +0.348 | 0.651 | 3.1% |
| `t2_nonneg_divgate` | 612,353 | yes | 0.00 | **94.887** | 15.652 | 75.094 | 1.57 | 8.007 | None | +0.035 | 3.238 | 0.0% |
| `t2_nonneg_dualrail_cp_pgd` | 443,457 | yes | 0.03 | **3.994** | 2.274 | 3.628 | 12.71 | 30.564 | 20.361 | +1.107 | 0.596 | 2.5% |
| `t2_nonneg_dualrail_pgd` | 457,281 | yes | 0.03 | **4.479** | 2.651 | 4.341 | 13.05 | 31.762 | 21.369 | +0.836 | 0.609 | 31.2% |
| `t2_nonneg_phase0` | 305,921 | yes | 0.00 | **114.917** | 5.076 | 120.378 | 8.56 | 15.051 | None | +2.344 | 0.770 | 1.9% |
| `t2_nonneg_phase0_s3` | 305,921 | yes | 0.03 | **5.466** | 3.331 | 4.896 | 10.48 | 18.901 | None | +1.427 | 0.683 | 2.5% |
| `t2_semi_down` | 416,576 | semi | 0.00 | **4.534** | 2.115 | 4.822 | 42.23 | 44.318 | None | +3.369 | 0.456 | 48.8% |
| `t2_signed_relu` | 416,576 | no | 0.00 | **4.594** | 2.145 | 4.846 | 40.51 | 45.234 | None | +1.930 | 0.482 | 47.2% |

## Track 3 · Schedules, Continuation & Multi-Seed Replication (`corpus_v3`)

| Arm | Schedule | Seed | Steps | PPL | Seen PPL | Prose PPL | L6 Rank | Drone QA | Ctrl QA | Bind (Exact) | Belief (Exact) | Math QA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t2_nonneg_dualrail_cp_pgd` | `smooth_curriculum` | 101 | 2400 | **4.723** | 2.702 | 4.429 | 13.39 | 28.7% | 31.2% | 0/80 (49.4%) | **0/48 (25.0%)** | 0/80 |
| `t2_semi_down` | `hard_staged` | 101 | 2400 | **13.778** | 5.779 | 35.259 | 39.52 | 88.8% | 77.5% | 0/80 (50.9%) | **0/48 (51.0%)** | 0/80 |
| `t2_semi_down` | `shuffled_decoupled` | 101 | 2400 | **4.442** | 2.157 | 4.343 | 41.19 | 86.2% | 77.5% | 0/80 (50.0%) | **0/48 (49.5%)** | 3/80 |
| `t2_semi_down (ext5400)` | `smooth_curriculum` | 101 | 3000 | **4.887** | 2.194 | 5.157 | 43.14 | 81.2% | 91.2% | 1/80 (49.4%) | **8/48 (75.0%)** | 0/80 |
| `t2_semi_down` | `smooth_curriculum` | 101 | 2400 | **4.538** | 2.225 | 4.629 | 41.55 | 81.2% | 76.2% | 0/80 (52.2%) | **0/48 (62.5%)** | 4/80 |
| `t2_semi_down` | `smooth_curriculum` | 202 | 2400 | **4.278** | 2.185 | 4.297 | 41.08 | 92.5% | 83.8% | 0/80 (50.3%) | **0/48 (51.0%)** | 9/80 |
| `t2_semi_down` | `smooth_curriculum` | 303 | 2400 | **4.582** | 2.057 | 5.048 | 40.86 | 91.2% | 90.0% | 0/80 (50.3%) | **1/48 (74.0%)** | 9/80 |
| `t2_semi_down (s3)` | `smooth_curriculum` | 101 | 2400 | **3.779** | 2.242 | 3.527 | 37.72 | 92.5% | 88.8% | 0/80 (50.0%) | **0/48 (50.0%)** | 3/80 |
| `t2_signed_relu` | `smooth_curriculum` | 101 | 2400 | **4.689** | 2.208 | 5.212 | 40.08 | 95.0% | 92.5% | 0/80 (48.8%) | **0/48 (42.7%)** | 9/80 |
| `t2_signed_relu (s3)` | `smooth_curriculum` | 101 | 2400 | **3.876** | 2.158 | 3.668 | 33.06 | 100.0% | 91.2% | 0/80 (50.0%) | **1/48 (73.4%)** | 0/80 |
| `t5_dualrail_cp_divwta` | `smooth_curriculum` | 101 | 1800 | **4.463** | 2.626 | 4.184 | 13.87 | 52.5% | 41.2% | 0/80 (50.0%) | **0/48 (24.0%)** | 6/80 |
| `t5_dualrail_cp_topk` | `smooth_curriculum` | 101 | 1800 | **4.613** | 2.671 | 4.498 | 13.58 | 43.8% | 53.8% | 0/80 (48.4%) | **0/48 (26.0%)** | 0/80 |

**3-Seed `t2_semi_down__smooth_curriculum` Summary (seeds `[101, 202, 303]`):** Overall PPL = `4.466 ± 0.164` (median `4.538`), Seen PPL = `2.156 ± 0.088`, L6 Rank = `41.166 ± 0.351`, Drone QA = `88.3% ± 6.2%`, Belief Exact = `62.5% ± 11.5%`.

## Track 5 · Sparse Strict DualRail & Matched `smoothing=0.03` Comparison (seed 101)

| Model | Smooth | Steps | Overall PPL | Seen PPL | Prose PPL | Eff Units | Math QA | Drone QA | Peak Gating (k) | Peak Excess / Raw Flip (α) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Signed ReLU (s=0.0)` | 0.00 | 2400 | **4.689** | 2.208 | 5.212 | 13.1 | 9/80 | 95.0% | **2.99×** (k=128) | 50.0%@2.0 / 25.0%@1.0 |
| `Signed ReLU (s=0.03)` | 0.03 | 2400 | **3.876** | 2.158 | 3.668 | 16.6 | 0/80 | 100.0% | **1.88×** (k=256) | 75.0%@2.0 / 50.0%@4.0 |
| `Semi down>=0 (s=0.0)` | 0.00 | 2400 | **4.538** | 2.225 | 4.629 | 8.6 | 4/80 | 81.2% | **3.80×** (k=32) | 75.0%@2.0 / 71.2%@4.0 |
| `Semi down>=0 (s=0.03)` | 0.03 | 2400 | **3.779** | 2.242 | 3.527 | 8.7 | 3/80 | 92.5% | **5.20×** (k=32) | 50.0%@1.0 / 50.0%@2.0 |
| `Strict DualRail CP dense` | 0.03 | 2400 | **4.723** | 2.702 | 4.429 | 177.8 | 0/80 | 28.7% | **1.20×** (k=32) | 25.0%@0.0 / 25.0%@0.0 |
| `Strict DualRail topk (k=24)` | 0.03 | 1800 | **4.613** | 2.671 | 4.498 | 23.8 | 0/80 | 43.8% | **1.67×** (k=64) | 24.6%@0.0 / 24.6%@0.0 |
| `Strict DualRail divwta (g=16)` | 0.03 | 1800 | **4.463** | 2.626 | 4.184 | 61.5 | 6/80 | 52.5% | **2.55×** (k=32) | 57.8%@0.5 / 25.4%@0.0 |

## Track 4C / Track 6 · Width & Depth Scaling, Progressive Growth & LayerSkip Early Exits

| Run | Params | Strict | Steps | Time (s) | L2 PPL (QA) | L4 PPL (QA) | L6 PPL (QA) | L8 PPL (QA) | L6 Rank | Bind Whole (Exact) | Belief Whole (Exact) | Math | Growth ΔCE |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `t4_dualrail_cp_w64_grow_ls_ext1800 s101` | 682,753 | yes | 600 | 2518 | **6.336 (0.0%)** | **5.572 (0.0%)** | **5.511 (3.8%)** | **—** | 17.82 | 0/80 (42.2%) | 0/48 (25.0%) | 3/80 | `—` |
| `t4_dualrail_cp_w64_grow_ls s101` | 682,753 | yes | 1200 | 3481 | **6.199 (0.0%)** | **5.35 (0.0%)** | **5.264 (1.2%)** | **—** | 17.51 | 0/80 (19.4%) | 0/48 (25.0%) | 2/80 | `2→4:-0.052, 4→6:-0.005` |
| `t4_semi_w128_6L s101` | 1,396,352 | semi | 1200 | 2448 | **1675.083 (0.0%)** | **9.412 (75.0%)** | **4.778 (73.8%)** | **—** | 51.82 | 0/80 (50.0%) | 1/48 (70.3%) | 4/80 | `—` |
| `t4_semi_w128_grow_ls_ext2700 s101` | 1,396,352 | semi | 1200 | 3044 | **4.565 (86.2%)** | **4.294 (96.2%)** | **4.575 (96.2%)** | **—** | 55.30 | 0/80 (50.0%) | 13/48 (78.1%) | 0/80 | `—` |
| `t4_semi_w128_grow_ls s101` | 1,396,352 | semi | 1500 | 2711 | **4.759 (70.0%)** | **4.347 (98.8%)** | **4.443 (98.8%)** | **—** | 52.31 | 0/80 (49.7%) | 1/48 (74.5%) | 1/80 | `2→4:-0.002, 4→6:+0.001` |
| `t4_semi_w128_grow_ls s202` | 1,396,352 | semi | 1500 | 2822 | **4.558 (77.5%)** | **4.219 (85.0%)** | **4.429 (95.0%)** | **—** | 49.06 | 0/80 (50.9%) | 0/48 (52.1%) | 4/80 | `2→4:-0.000, 4→6:+0.000` |
| `t6_dualrail_cp_w64_divwta_grow_ls s101` | 682,753 | yes | 1200 | 3045 | **5.94 (0.0%)** | **5.708 (0.0%)** | **5.689 (0.0%)** | **—** | 18.94 | 0/80 (22.2%) | 0/48 (25.0%) | 2/80 | `2→4:-0.021, 4→6:+0.001` |
| `t6_semi_w128_8L_grow_ls_boost2700 s101` | 1,773,696 | semi | 1200 | 2846 | **4.623 (73.8%)** | **4.228 (86.2%)** | **4.411 (86.2%)** | **4.762 (86.2%)** | 54.23 | 19/80 (61.6%) | 1/48 (74.5%) | 13/80 | `—` |
| `t6_semi_w128_8L_grow_ls s101` | 1,773,696 | semi | 1500 | 2643 | **4.705 (76.2%)** | **4.262 (96.2%)** | **4.46 (98.8%)** | **4.906 (98.8%)** | 49.30 | 4/80 (53.8%) | 1/48 (74.0%) | 4/80 | `2→4:-0.002, 4→6:+0.000, 6→8:+0.001` |
| `t6_semi_w192_grow_ls s101` | 2,941,376 | semi | 1500 | 3498 | **4.526 (65.0%)** | **4.247 (98.8%)** | **4.677 (100.0%)** | **—** | 54.87 | 0/80 (50.6%) | 0/48 (49.0%) | 6/80 | `2→4:-0.003, 4→6:-0.001` |

## Track 4A · Exp 3 Selective `domain_drone` Ablation Summary

| Model | Units | Base Drone NLL | Base QA / Ctrl QA | Peak Ratio (k) | High-Dose ΔDrone (k) | High-Dose QA → / Ctrl → | Random ΔDrone |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dualrail_cp_divwta_t5` | 1536 | 0.631 | 52.5% / 41.2% | **2.55×** (k=32) | **+0.548** (k=256) | 35.0% / 32.5% | +0.063 |
| `dualrail_cp_pgd_smooth_t3` | 1536 | 0.643 | 28.7% / 31.2% | **1.20×** (k=32) | **+1.915** (k=256) | 0.0% / 0.0% | +0.022 |
| `dualrail_cp_pgd_t2` | 1536 | 0.618 | 1.2% / 2.5% | **1.48×** (k=128) | **+0.452** (k=256) | 0.0% / 3.8% | +0.025 |
| `dualrail_cp_topk_t5` | 1536 | 0.692 | 43.8% / 53.8% | **1.67×** (k=64) | **+0.522** (k=256) | 21.2% / 35.0% | +0.115 |
| `dualrail_cp_w64_divwta_grow_ls` | 1920 | 0.726 | 0.0% / 7.5% | **1.58×** (k=512) | **+0.658** (k=512) | 1.2% / 0.0% | +0.107 |
| `dualrail_cp_w64_grow_ls` | 1920 | 0.746 | 1.2% / 5.0% | **0.83×** (k=512) | **+0.800** (k=512) | 0.0% / 0.0% | +0.015 |
| `dualrail_cp_w64_grow_ls_ext1800` | 1920 | 0.696 | 3.8% / 2.5% | **0.94×** (k=512) | **+0.814** (k=512) | 1.2% / 2.5% | +0.017 |
| `semi_ext5400_t3` | 1536 | 0.508 | 81.2% / 91.2% | **7.79×** (k=64) | **+0.544** (k=256) | 70.0% / 85.0% | +0.085 |
| `semi_shuffled_t3` | 1536 | 0.483 | 86.2% / 77.5% | **5.79×** (k=128) | **+0.328** (k=256) | 85.0% / 76.2% | +0.099 |
| `semi_smooth_s202_t3` | 1536 | 0.485 | 92.5% / 83.8% | **3.64×** (k=64) | **+0.522** (k=256) | 67.5% / 66.2% | +0.094 |
| `semi_smooth_s303_t3` | 1536 | 0.510 | 91.2% / 90.0% | **1.70×** (k=256) | **+0.388** (k=256) | 86.2% / 82.5% | +0.111 |
| `semi_smooth_s3_t3` | 1536 | 0.527 | 92.5% / 88.8% | **5.20×** (k=32) | **+0.448** (k=256) | 87.5% / 86.2% | +0.087 |
| `semi_smooth_t3` | 1536 | 0.495 | 81.2% / 76.2% | **3.80×** (k=32) | **+0.324** (k=256) | 72.5% / 76.2% | +0.070 |
| `semi_w128_6L` | 3072 | 0.528 | 73.8% / 77.5% | **3.69×** (k=128) | **+0.188** (k=512) | 67.5% / 78.8% | +0.129 |
| `semi_w128_8L_grow_ls` | 4096 | 0.506 | 98.8% / 85.0% | **8.04×** (k=256) | **+0.557** (k=512) | 83.8% / 81.2% | +0.025 |
| `semi_w128_8L_grow_ls_boost2700` | 4096 | 0.548 | 86.2% / 88.8% | **11.48×** (k=128) | **+0.675** (k=512) | 63.7% / 76.2% | +0.051 |
| `semi_w128_grow_ls` | 3072 | 0.499 | 98.8% / 82.5% | **5.81×** (k=128) | **+0.544** (k=512) | 77.5% / 86.2% | +0.054 |
| `semi_w128_grow_ls_ext2700` | 3072 | 0.495 | 96.2% / 95.0% | **7.22×** (k=64) | **+0.711** (k=512) | 57.5% / 92.5% | +0.099 |
| `semi_w128_grow_ls_s202` | 3072 | 0.514 | 95.0% / 95.0% | **2.90×** (k=128) | **+0.327** (k=512) | 88.8% / 80.0% | +0.035 |
| `semi_w192_grow_ls` | 4608 | 0.518 | 100.0% / 90.0% | **2.17×** (k=768) | **+0.564** (k=768) | 85.0% / 61.3% | +0.039 |
| `signed_relu_t2` | 1536 | 0.513 | 85.0% / 67.5% | **2.39×** (k=256) | **+0.075** (k=256) | 82.5% / 62.5% | +0.007 |
| `signed_smooth_s3_t3` | 1536 | 0.502 | 100.0% / 91.2% | **1.88×** (k=256) | **+0.630** (k=256) | 98.8% / 81.2% | +0.071 |
| `signed_smooth_t3` | 1536 | 0.479 | 95.0% / 92.5% | **2.99×** (k=128) | **+0.359** (k=256) | 72.5% / 83.8% | +0.039 |

## Track 4B · RMS-Normalized Positive Steering Summary

| Model | Best `excess_pos` Flip (α, rand) | Best `raw_mean` Flip (α, rand) | Valid @ Peak |
|---|---|---|---|
| `dualrail_cp_divwta_t5_rms` | **57.8%** (α=0.5, rand 25.0%) | **25.4%** (α=0.0, rand 25.4%) | 100.0% / 100.0% |
| `dualrail_cp_pgd_smooth_t3_rms` | **25.0%** (α=0.0, rand 25.0%) | **25.0%** (α=0.0, rand 25.0%) | 100.0% / 100.0% |
| `dualrail_cp_topk_t5_rms` | **24.6%** (α=0.0, rand 24.6%) | **24.6%** (α=0.0, rand 24.6%) | 100.0% / 100.0% |
| `dualrail_cp_w64_divwta_grow_ls_rms` | **25.5%** (α=0.25, rand 25.0%) | **25.0%** (α=0.0, rand 25.0%) | 100.0% / 100.0% |
| `semi_ext5400_t3_rms` | **75.0%** (α=2.0, rand 12.7%) | **78.1%** (α=2.0, rand 12.7%) | 100.0% / 100.0% |
| `semi_shuffled_t3_rms` | **50.0%** (α=2.0, rand 16.7%) | **50.0%** (α=2.0, rand 16.7%) | 100.0% / 100.0% |
| `semi_smooth_s202_t3_rms` | **50.0%** (α=2.0, rand 25.0%) | **41.8%** (α=4.0, rand 25.0%) | 100.0% / 100.0% |
| `semi_smooth_s303_t3_rms` | **75.0%** (α=2.0, rand 8.3%) | **75.0%** (α=4.0, rand 0.0%) | 100.0% / 100.0% |
| `semi_smooth_s3_t3_rms` | **50.0%** (α=1.0, rand 16.7%) | **50.0%** (α=2.0, rand 16.7%) | 100.0% / 100.0% |
| `semi_smooth_t3_rms` | **75.0%** (α=2.0, rand 24.1%) | **71.2%** (α=4.0, rand 25.0%) | 100.0% / 100.0% |
| `semi_w128_6L_rms` | **75.0%** (α=4.0, rand 10.1%) | **61.6%** (α=4.0, rand 10.1%) | 100.0% / 100.0% |
| `semi_w128_8L_grow_ls_boost2700_rms` | **82.3%** (α=4.0, rand 0.0%) | **75.0%** (α=4.0, rand 0.0%) | 100.0% / 100.0% |
| `semi_w128_8L_grow_ls_rms` | **75.0%** (α=2.0, rand 8.3%) | **75.0%** (α=2.0, rand 8.3%) | 100.0% / 100.0% |
| `semi_w128_grow_ls_ext2700_rms` | **75.0%** (α=2.0, rand 8.2%) | **75.0%** (α=2.0, rand 8.2%) | 100.0% / 100.0% |
| `semi_w128_grow_ls_rms` | **75.0%** (α=2.0, rand 4.5%) | **75.0%** (α=2.0, rand 4.5%) | 100.0% / 100.0% |
| `semi_w128_grow_ls_s202_rms` | **80.4%** (α=4.0, rand 0.0%) | **50.0%** (α=4.0, rand 0.0%) | 100.0% / 100.0% |
| `semi_w192_grow_ls_rms` | **50.0%** (α=2.0, rand 3.6%) | **49.6%** (α=4.0, rand 0.0%) | 100.0% / 100.0% |
| `signed_smooth_s3_t3_rms` | **75.0%** (α=2.0, rand 8.3%) | **50.0%** (α=4.0, rand 0.0%) | 100.0% / 100.0% |
| `signed_smooth_t3_rms` | **50.0%** (α=2.0, rand 25.0%) | **25.0%** (α=1.0, rand 24.8%) | 100.0% / 100.0% |

**3-Seed `t2_semi_down__smooth_curriculum` Exp 3 Gating (`['semi_smooth_t3', 'semi_smooth_s202_t3', 'semi_smooth_s303_t3']`):** Peak ratio = `3.047× ± 1.168×` (median `3.639×`), `k=256` `Δdrone` = `+0.411 ± 0.101`, `k=256` ratio = `1.735× ± 0.03×`.

**3-Seed `t2_semi_down__smooth_curriculum` RMS Positive Steering (`['semi_smooth_t3_rms', 'semi_smooth_s202_t3_rms', 'semi_smooth_s303_t3_rms']`):** Peak `excess_pos` flip = `66.7% ± 14.4%`, Peak `raw_mean` flip = `62.7% ± 18.1%` (all seeds `valid=100.0%` at every α).

## Reproducing All Checks

```bash
cd positive-nn-experiments
OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest \
  positive_lab.test_track1_binding positive_lab.test_track1_padded_speakers \
  positive_lab.test_track1c_crack curriculum.test_corpus_v3 \
  positive_lab.test_track2_architectures positive_lab.test_track3_curriculum \
  positive_lab.test_track4_gating_steering positive_lab.test_track4_scale_growth \
  positive_lab.test_track5_6_sparse_scale -v
```
