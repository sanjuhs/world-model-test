# Track 1 · Binding, Role-Split Induction Attention & Syntactically Padded Speakers

All runs are isolated from archived Phase 0–1.5 scripts. Gate for Track 1A/1B is **>= 361/450** complete 3-owner `brief` scenes (all 6 prompts right across both clause orders). Track 1C requires all 4 counterfactual prompts right (both owner swaps × both queried foods) with zero explicit word-equality feature.

## Track 1A & 1B · Mixed-Length Owner Retrieval

| Arm | Seed | Params | Strict | Semi | 3_brief /450 | Prompts /2700 | Middle /900 | Cycle Both /450 | 4_brief /450 | L8 Rank | Top-1 Energy | Time (s) | Gate |
|---|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `t1a_p0_2L` | 101 | 106,493 | no | no | **0** (0.0%) | 895 | 289 | 0 | 0 | 15.07 | 16.9% | 201.0 | **FAIL** |
| `t1a_p0_8L_base` | 101 | 402,173 | no | no | **0** (0.0%) | 898 | 316 | 0 | 0 | 16.46 | 13.8% | 697.5 | **FAIL** |
| `t1a_p0_8L_init02` | 101 | 402,173 | no | no | **0** (0.0%) | 912 | 291 | 0 | 0 | 16.03 | 14.2% | 732.2 | **FAIL** |
| `t1a_p0_8L_lr7` | 101 | 402,173 | no | no | **0** (0.0%) | 875 | 303 | 0 | 0 | 13.31 | 25.5% | 1001.6 | **FAIL** |
| `t1a_p0_8L_scaleinv` | 101 | 402,173 | no | no | **0** (0.0%) | 900 | 315 | 0 | 0 | 5.85 | 62.8% | 912.0 | **FAIL** |
| `t1a_tiny_2L` | 101 | 42,860 | no | no | **450** (100.0%) | 2700 | 900 | 450 | 450 | 21.45 | 10.3% | 140.4 | **PASS** |

### Track 1A/1B Frame Breakdown (Complete Scenes /450)

| Arm | Seed | 2_brief | 3_short | 3_full | 3_long | 3_alt | 3_brief | 4_brief | Same-All-3 /900 | Distinct-All-3 /900 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t1a_p0_2L` | 101 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 772 | 4 |
| `t1a_p0_8L_base` | 101 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 822 | 0 |
| `t1a_p0_8L_init02` | 101 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 822 | 0 |
| `t1a_p0_8L_lr7` | 101 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 749 | 0 |
| `t1a_p0_8L_scaleinv` | 101 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 845 | 1 |
| `t1a_tiny_2L` | 101 | 450 | 450 | 450 | 450 | 450 | 450 | 450 | 0 | 900 |

## Track 1C · Syntactically Padded Balanced Speakers (400 4-Prompt Groups per Slice)

| Arm | Seed | Regime | Params | Familiar /400 | New Names /400 | OOD Pad /400 | Nonce /400 | Fam Choice | OOD Choice | L Rank | Top-1 E | Prose/QA Clip | Time (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

### Track 1C Role Balance Check (Exact Answer Accuracy: Requester vs. Declarative)

| Arm | Seed | Fam Req / Decl | New Req / Decl | OOD Req / Decl | Nonce Req / Decl |
|---|---:|:---:|:---:|:---:|:---:|
