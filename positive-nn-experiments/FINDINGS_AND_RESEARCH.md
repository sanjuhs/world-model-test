# Completely Positive Neural Networks, Layer-Wise Understanding, and the Cognitive Core

This document summarizes our literature review, architectural analysis, and open scientific questions prior to running controlled experiments in Google Colab.

---

## 1. Largest Completely Positive / Non-Negative LLM

### Terminology
- **Non-Negative Neural Networks (NNNs):** Architectures constraining weights ($W \ge 0$) and/or activations ($h \ge 0$), closely inspired by **Non-Negative Matrix Factorization (NMF)** — where signals combine purely additively into interpretable, parts-based features without subtractive cancellation.
- **Semi-Nonnegative GPT (Semi-NGPT):** Li et al. (ICML Workshop) enforce structural non-negativity during pretraining to push Transformer representations toward sparsity, orthogonality, and monosemanticity.
- **Completely Positive (CP) Matrices & Maps:** A stricter mathematical class:
  - A symmetric matrix $M \in \mathbb{R}^{d \times d}$ is **completely positive** ($M \in \mathcal{CP}_d$) iff $M = B B^T$ for some entrywise non-negative factor $B \in \mathbb{R}_{\ge 0}^{d \times r}$.
  - In operator/quantum theory, a **completely positive map** $\Phi(\rho) = \sum_i K_i \rho K_i^\dagger$ preserves positive semidefiniteness even when tensored with an arbitrary ancillary system.

### Current Maximum Scale
- **There is currently no frontier multi-billion-parameter LLM with strictly non-negative weights ($W \ge 0$) across all layers.**
- Standard frontier Transformers (Llama, Qwen, Gemma, GPT, DeepSeek) only guarantee non-negativity on **softmax attention weights** (probability simplex), while Q/K/V/O projections, MLPs, and embeddings remain unconstrained real numbers.
- Published non-negative Transformer studies (e.g., Semi-NGPT) operate at **small academic / GPT-2 scale** (tens to hundreds of millions of parameters), not multi-billion scale.
- **Why strict $W \ge 0$ bottlenecks at scale:**
  1. **No subtractive cancellation / inhibition:** Standard neurons compute differences, negations, XOR-like gates, and suppression. Pure addition struggles to implement inhibition cleanly without dual channels or firing thresholds.
  2. **Hidden linearity trap:** If $x \ge 0$ and $W \ge 0$ with no bias, then $x W^T \ge 0$ everywhere, collapsing standard $\text{ReLU}(x W^T)$ to the identity function! Genuine nonlinearity under strict non-negativity requires **non-negative firing thresholds** $\text{ReLU}(x W^T - \tau)$ ($\tau \ge 0$), saturation nonlinearities, or attention softmax.
  3. **Normalization & positional traps:** Standard `LayerNorm` subtracts the mean (re-introducing negative values), and RoPE applies rotation matrices with negative entries (`-sin`, negative `cos`). A truly non-negative Transformer must use **RMSNorm** (with $\gamma \ge 0$) and **non-negative positional embeddings**.

---

## 2. Strictly Positive Networks vs. Completely Positive Maps

| Dimension | Strictly Positive / Non-Negative Networks | Semi-Nonnegative (Semi-NGPT style) | Completely Positive (CP) Factorized Networks |
| :--- | :--- | :--- | :--- |
| **Weight Constraint** | All weights $W \ge 0$ | Signed attention/embeddings; sparse non-negative MLP features $h \ge 0$ + $W_{\text{down}} \ge 0$ | Factorized operators $M = B B^T$ with $B \ge 0$ |
| **Activation Sign** | Strictly $h \ge 0$ everywhere | Residual signed; MLP features $h \ge 0$ | Strictly $h \ge 0$ everywhere |
| **Nonlinearity** | Thresholded ReLU $\text{ReLU}(x W^T - \tau)$ ($\tau \ge 0$) + softmax | Standard ReLU / SwiGLU + L1 sparsity | Symmetric CP block $\text{ReLU}(x B - \tau) B^T$ (local Jacobian $B_S B_S^T \in \mathcal{CP}_d$) |
| **Interpretability Benefit** | Purely additive attribution; zero cancellation | Balances expressivity with traceable, monosemantic MLP features | Stricter cone geometry; symmetric PSD local operators; convex relaxation & verification links |
| **Expressivity Risk** | High (no inhibition) | Low–Moderate | Highest (symmetric PSD + non-negative constraint) |

We test **all four** (including an unconstrained ReLU baseline) in a controlled head-to-head experiment in Experiment 2.

---

## 3. Layer-by-Layer Understanding & Progressive Answering (3B–4B LLMs)

### What Existing 3B–4B Models Already Exhibit
Mechanistic interpretability tools reveal a robust depth hierarchy in standard 3B–4B models (e.g., `Qwen2.5-3B`, `Llama-3.2-3B`, `Gemma-3-4B`):
- **Early layers (~1–25% depth):** Surface token identity, bigrams, local syntax, copying, and low-level formatting.
- **Middle layers (~30–70% depth):** Factual entity retrieval (often localized in MLP key-value memories) and compositional semantic assembly.
- **Late layers (~75–100% depth):** Probability sharpening, multi-step logical verification, output formatting, and final token calibration.

### Why Raw Early Exits Look Noisy — and How to Fix Them
- **Logit Lens** applies the final unembedding head directly to intermediate layer residual states $h_\ell$. Early layers often appear noisy because intermediate residual streams live in a **rotated coordinate basis** relative to the final layer.
- **Tuned Lens** (Belrose et al., 2023) trains a tiny per-layer affine translator ($A_\ell h_\ell + b_\ell$) to undo basis rotation, exposing true intermediate predictions much earlier.
- **LayerSkip** (Elhoushi et al., Meta, 2024; public checkpoints such as `facebook/layerskip-llama3.2-1B` and `facebook/layerskip-llama3-8B`) explicitly trains models with **progressive layer dropout** (higher dropout on deeper layers) + **shared early-exit loss across all layers**, enabling true progressive answering from shallow to deep layers within a single model.

---

## 4. Selective Capability Gating (Depth Tiers & Circuit Ablation)

Motivating scenario: most everyday users do not need specialized or high-risk capabilities (for example, advanced drone engineering / aerodynamics design). Two complementary mechanisms follow naturally from our experiments:

1. **Depth-Based Gating (LayerSkip / Early Exit):** Serve shallower exits (e.g., layers 1–6) for lightweight general tasks and reserve deeper layers for nuanced reasoning.
   - *Key empirical question:* Does depth cleanly separate general language from specialized domain knowledge, or do some memorized domain facts already appear in middle layers?
2. **Neuron / Circuit-Based Gating (Positive Attribution Ablation):** Identify neurons most selective for a restricted topic domain and zero/mask only those neurons.
   - *Hypothesis:* In unconstrained networks, superposition and negative cancellation entangle features so ablating topic neurons causes collateral damage to general language. In non-negative / semi-nonnegative / CP networks, purely additive parts-based neurons should yield a cleaner **Pareto frontier** (larger drop on target domain per unit of general-language degradation).
   - *Caveat:* Even with non-negativity, polysemantic sharing can still occur when vocabulary/concept count exceeds hidden width (`d_ff`), so empirical testing is essential.

---

## 5. The "Cognitive Core" Question: Facts vs. Fact-Free Understanding vs. Consciousness

### Can These Experiments Uncover a "Cognitive Core"?
**Partially yes — specifically for separating memorized facts from fact-free algorithmic reasoning:**
- In neural language models, **encyclopedic fact lookup** (e.g., *"The capital of France is Paris"*) and **fact-free structural reasoning** (e.g., resolving *"Zorx is heavier than Blip; Blip is heavier than Quaz -> lightest is Quaz"* over brand-new nonsense symbols that never appeared in pretraining) rely on measurably different mechanisms:
  - Memorized facts concentrate heavily in **early-to-mid MLP key-value projections**.
  - Fact-free relational/algorithmic reasoning relies heavily on **attention routing circuits** (induction, variable binding, comparison heads) and deeper compositional layers.
- By probing **memorized facts** vs. **nonce-symbol algorithmic logic** layer-by-layer (Experiment 1) and across our 4 constrained architectures (Experiment 2), we can directly measure whether a compact, traceable **reasoning core** emerges separately from stored facts.

### Important Scientific Boundaries (What This Will *Not* Prove)
- **Fact-free reasoning $\neq$ Consciousness:** Discovering clean reasoning circuits decoupled from memorized facts is a major step toward a lightweight **cognitive core** (which could plug into external memory/tools on demand), but it does **not** by itself produce a "conscious engine."
- Consciousness involves unresolved scientific and philosophical questions (subjective experience, persistent self-modeling, closed-loop embodied agency, homeostatic goals) that static next-token prediction over text does not capture.
- Keeping that distinction sharp ensures our experiments produce real, reproducible scientific signal rather than hype.
