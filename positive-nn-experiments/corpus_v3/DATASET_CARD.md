---
language:
- en
license: mit
task_categories:
- text-generation
- question-answering
tags:
- positive-neural-networks
- mechanistic-interpretability
- curriculum-learning
- counterfactual-reasoning
- completely-positive
pretty_name: Positive NN Experiments — Corpus v3 (Synthetic Multi-Domain Curriculum)
---

# Corpus v3 · Synthetic Multi-Stage Curriculum

Self-contained, deterministic (`seed=30301`), 4-stage × 7-source benchmark corpus designed for strictly nonnegative, completely positive (CP), semi-nonnegative, and unconstrained causal Transformer language models.

## Key Improvements Over `corpus_v1` and `corpus_v2`

- **Balanced counterfactual binding (15%):** Every family has 4 prompts (2 owner swaps × 2 queried items), 50/50 balanced roles (`asked for` vs `wanted`), independent random syntactic padding, and disjoint unordered object pairs across splits.
- **Surface-invariant belief & deception (10%):** 4-scene minimal-pair families (`truth`, `mistake`, `lie`, `unknown`) with **identical word count, color counts, and claim sentence** inside every family.
- **Fact-free cognitive core (10%):** Completely disjoint nonce-symbol pools across `train`, `val`, and `test`.
- **Dense benign technical domains (20%):** 10% `domain_drone` (quadrotor aerodynamics, PID, ESC PWM, LiPo, IMU, MAVLink) + 10% controls (5% `domain_culinary`, 5% `domain_astronomy`) so held-out domain NLL drops cleanly below `log(V)` before capability-gating ablations.
- **Window safety:** Every record fits strictly inside `<= 128` tokens (no split QA boundaries).

## Split & Token Summary

| Split | Examples | Total Targets | Stage 1 | Stage 2 | Stage 3 | Stage 4 |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 108,876 | 4,000,898 | 1,000,199 | 1,000,235 | 1,000,245 | 1,000,219 |
| `val` | 4,099 | 161,308 | 40,279 | 40,319 | 40,333 | 40,377 |
| `test` | 4,144 | 161,270 | 40,258 | 40,353 | 40,262 | 40,397 |

## Split and shortcut checks

The prompt check covers nonempty questions. Prose can repeat across splits. The exact text check counts every matching record in the later split. See the [audit and revised evaluation](../EARLIER_REVIEW.md) before comparing scores.

| Check | Result | Target |
|---|---:|---:|
| Prompt overlap (train/val, train/test, val/test) | `{'train_val': 0, 'train_test': 0, 'val_test': 0}` | 0 |
| Exact text matches (train/val, train/test, val/test) | `{'train_val': 66, 'train_test': 77, 'val_test': 0}` | report |
| Binding train roles | `{'requester': 9694, 'declarative': 9694}` | ~50/50 |
| Binding first-entity heuristic complete families | `0/196` | 0 |
| Belief surface-invariance violations | `0` | 0 |
| Belief majority-class complete families | `0/48` | 0 |
| Cognitive-core nonce train/val overlap | `0` | 0 |
| Prose-only name leaks in binding QA | `0` | 0 |

## Reproduction

```bash
python3 -B -m curriculum.corpus_v3 --build
python3 -B -m unittest curriculum.test_corpus_v3 -v
```

**Tokenizer:** ByteLevel BPE, `vocab_size=2048`, `<pad>=0, <unk>=1, <bos>=2, <eos>=3`, SHA-256 `68a1d251ac6376f210cb7740d13e1b269d2cb6ee092d951465a2177500583804`.
