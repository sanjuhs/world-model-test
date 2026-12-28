---
language:
- en
license: mit
tags:
- positive-neural-networks
- completely-positive
- semi-nonnegative
- mechanistic-interpretability
- curriculum-learning
- layerskip
datasets:
- sanjuhs/positive-nn-experiments-corpora
---

# Positive & Semi-Nonnegative Language Models (Tracks 1–6)

Checkpoints and experimental telemetry from `sanjuhs/world-model-test` exploring strictly nonnegative zero-subtraction **DualRail CP PGD** (dense & sparse `topk`/`divwta`), **Semi-Nonnegative (`down >= 0`)**, and **Signed ReLU** causal Transformer LMs trained with paired-family decoupled optimization, competence-gated curriculum learning, progressive depth growth (`2L→4L→6L[→8L]`), LayerSkip early exits, and `reasoning_boost` Stage-4 continuation on `corpus_v3` (`vocab=2048`).

## Key Checkpoints & Headline Results

| Checkpoint | Params | Constraints | Overall PPL | Seen PPL | Key Capability |
|---|---:|---|---:|---:|---|
| `t2_nonneg_dualrail_cp_pgd_s101` | 443k | 100% strict zero-sub (`W,h,logits >= 0`) | 3.994 | 2.274 | Prose PPL 3.628, Cen Rank 30.6, Diff Rank 20.4 |
| `t2_nonneg_dualrail_cp_pgd__smooth_curriculum_s101` | 443k | 100% strict zero-sub | 4.723 | 2.702 | Binding exact 49.4%, Prose PPL 4.429, Drone QA 28.8% |
| `t5_dualrail_cp_divwta__smooth_curriculum_s101` | 443k | 100% strict zero-sub (`divwta g=16`) | 4.463 | 2.626 | Prose 4.184, Math 6/80, 2.55× gating, 57.8% excess steering |
| `t4_dualrail_cp_w64_grow_ls_ext1800_s101` | 683k | 100% strict zero-sub + LayerSkip | 5.511 (L4: 5.572) | 3.305 | Dense strict Cen Rank 37.0 / Uncen 17.8, Bind 42.2% |
| `t6_dualrail_cp_w64_divwta_grow_ls_s101` | 683k | 100% strict zero-sub (`divwta g=16`) + LayerSkip | 5.689 (L2: 5.940) | 3.227 | Record strict Cen Rank 40.0 / Uncen 18.9, eff_units 66.7 |
| `t2_semi_down__smooth_curriculum_ext5400_s101` | 417k | Semi (`down >= 0`) | 4.887 | 2.194 | Belief 8/48 complete families (16.7%), 144/192 prompts (75%), 7.79× gating, 78.1% steering |
| `t4_semi_w128_grow_ls_ext2700_s101` | 1.40M | Semi (`down >= 0`) + LayerSkip | 4.575 (L4: 4.294) | 2.240 | Belief 13/48 complete families (27.1%), 150/192 prompts (78.1%), 7.22× gating (coll=-0.002) |
| `t4_semi_w128_grow_ls_s202` | 1.40M | Semi (`down >= 0`) + LayerSkip | 4.429 (L4: 4.219) | 2.130 | Best LayerSkip L2=4.558 / L4=4.219, 80.4% steering |
| `t6_semi_w128_8L_grow_ls_boost2700_s101` | 1.77M | Semi (`down >= 0`) 8L + LayerSkip + `reasoning_boost` | 4.762 (L4: 4.228) | 2.330 | Bind 19/80 s12 / 18/80 s34, Math 13/80, 11.48× gating |
| `t6_semi_w192_grow_ls_s101` | 2.94M | Semi (`down >= 0`) 6L + LayerSkip | 4.677 (L2: 4.526) | 2.234 | 100.0% Drone QA, record Cen Rank 60.7, Math 6/80 |

## Limitations & Provenance

- Trained on synthetic, shortcut-audited `corpus_v3` (4M train tokens) for mechanistic research — not general-purpose chat models.
- Strict PGD arms use `label_smoothing=0.03` and temperature cap `<=2.0` to avoid unbounded CE on unseen validation tokens; original Signed/Semi baselines used `smoothing=0.0`, and Track 5 adds matched `smoothing=0.03` controls (`tag=s3`).
- Full metrics, code, and reproduction tests live in `https://github.com/sanjuhs/world-model-test`.
