# Track 1 · Binding, Role-Split Induction Attention & Syntactically Padded Speakers

All runs are isolated from archived Phase 0–1.5 scripts. Track 1A/1B gate: **>= 361/450** complete 3-owner `brief` scenes (all 6 prompts right across both clause orders). Track 1C / 1C-v2 require all 4 counterfactual prompts right (both owner swaps × both queried foods) with zero explicit word-equality feature.

## Track 1A & 1B · Mixed-Length Owner Retrieval

| Arm | Seed | Params | Strict | Semi | 3_brief /450 | Prompts /2700 | Middle /900 | Cycle Both /450 | 4_brief /450 | L8 Rank | Top-1 Energy | Time (s) | Gate |
|---|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `t1a_p0_2L` | 101 | 106,493 | no | no | **0** (0.0%) | 895 | 289 | 0 | 0 | 15.07 | 16.9% | 201.0 | **FAIL** |
| `t1a_p0_8L_base` | 101 | 402,173 | no | no | **0** (0.0%) | 898 | 316 | 0 | 0 | 16.46 | 13.8% | 697.5 | **FAIL** |
| `t1a_p0_8L_init02` | 101 | 402,173 | no | no | **0** (0.0%) | 912 | 291 | 0 | 0 | 16.03 | 14.2% | 732.2 | **FAIL** |
| `t1a_p0_8L_lr7` | 101 | 402,173 | no | no | **0** (0.0%) | 875 | 303 | 0 | 0 | 13.31 | 25.5% | 1001.6 | **FAIL** |
| `t1a_p0_8L_scaleinv` | 101 | 402,173 | no | no | **0** (0.0%) | 900 | 315 | 0 | 0 | 5.85 | 62.8% | 912.0 | **FAIL** |
| `t1a_tiny_2L` | 101 | 42,860 | no | no | **450** (100.0%) | 2700 | 900 | 450 | 450 | 21.45 | 10.3% | 140.4 | **PASS** |
| `t1b_nonneg_qk_all` | 101 | 238,270 | yes | no | **445** (98.9%) | 2695 | 897 | 440 | 398 | 12.69 | 37.8% | 1137.7 | **PASS** |
| `t1b_nonneg_qk_all` | 202 | 238,270 | yes | no | **447** (99.3%) | 2697 | 897 | 439 | 420 | 10.84 | 39.2% | 1205.1 | **PASS** |
| `t1b_nonneg_qk_all` | 303 | 238,270 | yes | no | **445** (98.9%) | 2695 | 895 | 443 | 411 | 10.10 | 40.6% | 1181.3 | **PASS** |
| `t1b_nonneg_rolesplit` | 101 | 254,654 | yes | no | **98** (21.8%) | 1920 | 663 | 82 | 2 | 9.87 | 48.1% | 1134.5 | **FAIL** |
| `t1b_semi_rolesplit_alibi` | 101 | 385,789 | no | yes | **413** (91.8%) | 2656 | 875 | 407 | 309 | 17.40 | 13.2% | 829.0 | **PASS** |
| `t1b_semi_rolesplit_alibi` | 202 | 385,789 | no | yes | **440** (97.8%) | 2690 | 891 | 437 | 218 | 15.96 | 12.8% | 852.7 | **PASS** |
| `t1b_semi_rolesplit_alibi` | 303 | 385,789 | no | yes | **448** (99.6%) | 2698 | 900 | 447 | 143 | 16.76 | 12.8% | 874.3 | **PASS** |
| `t1b_semi_rolesplit_rms` | 101 | 385,789 | no | yes | **450** (100.0%) | 2700 | 900 | 450 | 0 | 19.42 | 9.8% | 1034.4 | **PASS** |
| `t1b_signed_rolesplit_rms` | 101 | 385,789 | no | no | **449** (99.8%) | 2699 | 899 | 449 | 61 | 18.20 | 10.8% | 1044.8 | **PASS** |
| `t1b_signed_rolesplit_std` | 101 | 385,789 | no | no | **0** (0.0%) | 862 | 290 | 0 | 0 | 14.17 | 15.2% | 885.6 | **FAIL** |

### Multi-Seed Track 1B Confirmation Summary

| Arm | Seeds | Passed | 3_brief Median (Min–Max) | 4_brief Median (Min–Max) | Cycle Both Median | Rank Median |
|---|---:|---:|---:|---:|---:|---:|
| `t1b_nonneg_qk_all` | 3 | 3/3 | **445.0** (445–447) | **411.0** (398–420) | 440.0 | 10.84 |
| `t1b_semi_rolesplit_alibi` | 3 | 3/3 | **440.0** (413–448) | **218.0** (143–309) | 437.0 | 16.76 |

### Track 1A/1B Frame Breakdown (Complete Scenes /450)

| Arm | Seed | 2_brief | 3_short | 3_full | 3_long | 3_alt | 3_brief | 4_brief | Same-All-3 /900 | Distinct-All-3 /900 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t1a_p0_2L` | 101 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 772 | 4 |
| `t1a_p0_8L_base` | 101 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 822 | 0 |
| `t1a_p0_8L_init02` | 101 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 822 | 0 |
| `t1a_p0_8L_lr7` | 101 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 749 | 0 |
| `t1a_p0_8L_scaleinv` | 101 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 845 | 1 |
| `t1a_tiny_2L` | 101 | 450 | 450 | 450 | 450 | 450 | 450 | 450 | 0 | 900 |
| `t1b_nonneg_qk_all` | 101 | 450 | 445 | 447 | 447 | 447 | 445 | 398 | 0 | 895 |
| `t1b_nonneg_qk_all` | 202 | 450 | 447 | 446 | 447 | 448 | 447 | 420 | 0 | 898 |
| `t1b_nonneg_qk_all` | 303 | 450 | 445 | 445 | 445 | 445 | 445 | 411 | 0 | 896 |
| `t1b_nonneg_rolesplit` | 101 | 297 | 99 | 98 | 94 | 95 | 98 | 2 | 77 | 265 |
| `t1b_semi_rolesplit_alibi` | 101 | 450 | 414 | 414 | 414 | 414 | 413 | 309 | 1 | 859 |
| `t1b_semi_rolesplit_alibi` | 202 | 450 | 441 | 441 | 440 | 440 | 440 | 218 | 0 | 890 |
| `t1b_semi_rolesplit_alibi` | 303 | 450 | 448 | 448 | 448 | 448 | 448 | 143 | 0 | 898 |
| `t1b_semi_rolesplit_rms` | 101 | 450 | 450 | 450 | 450 | 450 | 450 | 0 | 0 | 900 |
| `t1b_signed_rolesplit_rms` | 101 | 450 | 450 | 450 | 450 | 450 | 449 | 61 | 0 | 899 |
| `t1b_signed_rolesplit_std` | 101 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 829 | 1 |

## Track 1C · Syntactically Padded Balanced Speakers (v1, Untied, 3k steps)

| Arm | Seed | Params | Familiar /400 | New Names /400 | OOD Pad /400 | Nonce /400 | Fam Choice | OOD Choice | Nonce Choice | L Rank | Top-1 E | Prose/QA Clip | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p1c_nonneg_rolesplit_4L_paired` | 101 | 146,226 | **0** (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 49.8% | 50.7% | 49.9% | 2.93 | 78.5% | 100% / 93% | 403.7 |
| `p1c_semi_rolesplit_4L_ord` | 101 | 211,825 | **0** (0.0%) | 0 (0.0%) | 1 (0.2%) | 0 (0.0%) | 49.9% | 50.1% | 49.9% | 8.07 | 49.8% | 26% / 0% | 227.2 |
| `p1c_semi_rolesplit_4L_paired` | 101 | 211,825 | **0** (0.0%) | 0 (0.0%) | 1 (0.2%) | 0 (0.0%) | 49.7% | 50.0% | 49.9% | 8.52 | 47.7% | 100% / 73% | 423.6 |
| `p1c_semi_rolesplit_8L_paired` | 101 | 400,753 | **0** (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 49.9% | 49.6% | 50.2% | 7.88 | 50.0% | 100% / 75% | 838.8 |
| `p1c_signed_4L_ord` | 101 | 220,017 | **1** (0.2%) | 0 (0.0%) | 2 (0.5%) | 0 (0.0%) | 50.1% | 50.4% | 50.1% | 10.35 | 18.4% | 4% / 0% | 158.7 |
| `p1c_signed_4L_paired` | 101 | 220,017 | **0** (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 49.5% | 49.9% | 50.2% | 11.86 | 18.9% | 38% / 70% | 256.6 |

### Track 1C · Syntactically Padded Balanced Speakers (v1, Untied, 3k steps) — Role Balance (Requester vs. Declarative Exact Accuracy)

| Arm | Seed | Fam Req / Decl | New Req / Decl | OOD Req / Decl | Nonce Req / Decl |
|---|---:|:---:|:---:|:---:|:---:|
| `p1c_nonneg_rolesplit_4L_paired` | 101 | 49.0% / 50.6% | 0.0% / 0.0% | 49.8% / 49.5% | 0.0% / 0.0% |
| `p1c_semi_rolesplit_4L_ord` | 101 | 50.5% / 49.4% | 0.0% / 0.0% | 50.1% / 50.0% | 0.0% / 0.0% |
| `p1c_semi_rolesplit_4L_paired` | 101 | 49.0% / 50.4% | 0.0% / 0.0% | 52.5% / 47.2% | 0.0% / 0.0% |
| `p1c_semi_rolesplit_8L_paired` | 101 | 49.8% / 50.1% | 0.0% / 0.0% | 49.6% / 49.6% | 0.0% / 0.0% |
| `p1c_signed_4L_ord` | 101 | 49.4% / 46.4% | 0.0% / 0.0% | 49.1% / 46.8% | 0.0% / 0.0% |
| `p1c_signed_4L_paired` | 101 | 49.1% / 49.9% | 0.0% / 0.0% | 49.2% / 50.1% | 0.0% / 0.0% |

## Track 1C-v2 · Tied Embeddings + 6L ALL-ALiBi + Decoupled Clipping (6k steps)

| Arm | Seed | Params | Familiar /400 | New Names /400 | OOD Pad /400 | Nonce /400 | Fam Choice | OOD Choice | Nonce Choice | L Rank | Top-1 E | Prose/QA Clip | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t1c_v2_nonneg_qk_tied` | 101 | 184,306 | **0** (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 50.5% | 49.7% | 49.9% | 4.45 | 67.7% | 99% / 60% | 2121.3 |
| `t1c_v2_semi_alibi_tied` | 101 | 294,961 | **91** (22.8%) | 0 (0.0%) | 42 (10.5%) | 0 (0.0%) | 58.4% | 57.3% | 49.9% | 12.73 | 25.7% | 16% / 15% | 1527.5 |
| `t1c_v2_semi_alibi_untied` | 101 | 306,289 | **1** (0.2%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 49.0% | 50.4% | 50.2% | 13.66 | 28.2% | 15% / 17% | 1555.7 |
| `t1c_v2_signed_alibi_tied` | 101 | 294,961 | **179** (44.8%) | 0 (0.0%) | 19 (4.8%) | 0 (0.0%) | 78.5% | 59.7% | 49.9% | 15.12 | 20.9% | 14% / 15% | 1555.5 |

### Track 1C-v2 · Tied Embeddings + 6L ALL-ALiBi + Decoupled Clipping (6k steps) — Role Balance (Requester vs. Declarative Exact Accuracy)

| Arm | Seed | Fam Req / Decl | New Req / Decl | OOD Req / Decl | Nonce Req / Decl |
|---|---:|:---:|:---:|:---:|:---:|
| `t1c_v2_nonneg_qk_tied` | 101 | 49.9% / 51.1% | 0.0% / 0.0% | 41.5% / 41.1% | 0.0% / 0.0% |
| `t1c_v2_semi_alibi_tied` | 101 | 55.9% / 60.9% | 0.0% / 0.0% | 55.4% / 59.0% | 0.0% / 0.0% |
| `t1c_v2_semi_alibi_untied` | 101 | 48.5% / 49.5% | 0.0% / 0.0% | 50.4% / 50.5% | 0.0% / 0.0% |
| `t1c_v2_signed_alibi_tied` | 101 | 77.2% / 79.8% | 0.0% / 0.0% | 56.1% / 62.3% | 0.0% / 0.0% |
