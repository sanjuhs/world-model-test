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

# Positive & Semi-Nonnegative Language Models (Tracks 1–4)

Checkpoints and experimental telemetry from `sanjuhs/world-model-test` exploring strictly nonnegative zero-subtraction **DualRail CP PGD**, **Semi-Nonnegative (`down >= 0`)**, and **Signed ReLU** causal Transformer LMs trained with paired-family decoupled optimization, competence-gated curriculum learning, progressive depth growth (`2L→4L→6L`), and LayerSkip early exits on `corpus_v3` (`vocab=2048`).

## Key Checkpoints & Headline Results

| Checkpoint | Params | Constraints | Overall PPL | Seen PPL | Key Capability |
|---|---:|---|---:|---:|---|
| `t2_nonneg_dualrail_cp_pgd_s101` | 443k | 100% strict zero-sub (`W,h,logits >= 0`) | 3.994 | 2.274 | Prose PPL 3.628, Cen Rank 30.6, Diff Rank 20.4 |
| `t2_nonneg_dualrail_cp_pgd__smooth_curriculum_s101` | 443k | 100% strict zero-sub | 4.723 | 2.702 | Binding exact 49.4%, Prose PPL 4.429, Drone QA 28.8% |
| `t4_dualrail_cp_w64_grow_ls_ext1800_s101` | 683k | 100% strict zero-sub + LayerSkip | 5.511 (L4: 5.572) | 3.305 | Record strict Cen Rank 37.0 / Uncen 17.8, Bind 42.2% |
| `t2_semi_down__smooth_curriculum_ext5400_s101` | 417k | Semi (`down >= 0`) | 4.887 | 2.194 | Belief 8/48 whole (75%), 7.79× gating, 78.1% steering |
| `t4_semi_w128_grow_ls_ext2700_s101` | 1.40M | Semi (`down >= 0`) + LayerSkip | 4.575 (L4: 4.294) | 2.240 | Belief 13/48 whole (78.1%), 7.22× gating (coll=-0.002), 75% steering |
| `t4_semi_w128_grow_ls_s202` | 1.40M | Semi (`down >= 0`) + LayerSkip | 4.429 (L4: 4.219) | 2.130 | Best LayerSkip L2=4.558 / L4=4.219, Drone/Ctrl QA 95% |

## Limitations & Provenance

- Trained on synthetic, shortcut-audited `corpus_v3` (4M train tokens) for mechanistic research — not general-purpose chat models.
- Strict PGD arms use `label_smoothing=0.03` and temperature cap `<=2.0` to avoid unbounded CE on unseen validation tokens; Signed/Semi baselines use `smoothing=0.0`.
- Full metrics, code, and reproduction tests live in `https://github.com/sanjuhs/world-model-test`.
