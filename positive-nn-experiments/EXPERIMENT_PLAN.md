# Experiment Plan (Google Colab GPU Workflow)

This directory contains three sequential, reproducible experiments designed to run comfortably within a **Google Colab** budget (targeting ~5–20 compute units total on an L4 or A100 GPU, and also compatible with a free/standard T4 GPU via automatic batch-size scaling).

---

## Folder Structure

```text
positive-nn-experiments/
├── FINDINGS_AND_RESEARCH.md          # Full literature synthesis & hypotheses
├── EXPERIMENT_PLAN.md                # This step-by-step protocol
├── build_colab_notebook.py           # Generates the standalone Colab .ipynb from experiments/
├── positive_nn_colab_experiments.ipynb # Self-contained Google Colab notebook (upload & Run All)
└── experiments/
    ├── __init__.py
    ├── models.py                     # 4 matched Transformers + LayerSkip multi-exit supervision
    ├── datasets.py                   # Real TinyStories + structured tiers, cognitive-core logic & domains
    ├── exp1_real_llm_layers.py       # Real 3B LLM Logit Lens, Tuned Lens, progressive exits & neuron maps
    ├── exp2_constrained_matrix.py    # 4-way constrained training & per-layer emergence evaluation
    └── exp3_capability_gating.py     # Depth gating & neuron ablation Pareto comparison across all 4 models
```

---

## Step-by-Step Experiments

### Experiment 1 — Real 3B LLM Layer-by-Layer Probing & Cognitive Core Separation
- **Default Model:** `Qwen/Qwen2.5-3B-Instruct` (36 layers, ungated on HuggingFace, ~6 GB VRAM in bf16/fp16).
  - Optional add-on: `facebook/layerskip-llama3.2-1B` when `HF_TOKEN` is supplied in Colab Secrets.
- **What We Measure:**
  1. **Logit Lens (raw)** vs. **Tuned Lens (learned per-layer affine adapters)** across all 36 layers on 6 prompt tiers:
     - Tier 1: Alphabets & counting sequences
     - Tier 2: Basic arithmetic
     - Tier 3: Everyday syntax
     - Tier 4: Memorized world facts
     - Tier 5: **Fact-Free Cognitive Core** (novel nonce-word transitive logic & variable binding — zero memorization possible)
     - Tier 6: Specialized domain knowledge (benign drone/UAV aerodynamics & telemetry vs. culinary & astronomy controls)
  2. **Progressive Early-Exit Generation:** Actually generates text exiting at depths `[6, 12, 18, 24, 30, 36]` via Tuned Lens (or native exit head on LayerSkip) so you can inspect answers sharpening with depth.
  3. **Per-Layer Neuron Selectivity & Facts vs. Logic Localization:** Tracks MLP neuron activations across layers to see where memorized facts peak vs. where fact-free reasoning peaks, and tests top-k neuron ablation on the drone-engineering probe in a real 3B model.
- **Colab Runtime Estimate:** ~3–6 min on A100/L4 (~8–12 min on T4).

### Experiment 2 — 4-Way Controlled Constrained Transformer Matrix (with LayerSkip Multi-Exit Loss)
- **Architectures (Matched Depth `L=8`, Width `d=256`, `4 heads`, `d_ff=512`):**
  1. `baseline` — Unconstrained weights, learned positional embeddings, RMSNorm, ReLU MLP.
  2. `strictly_positive` — All weights $W \ge 0$ (PGD clamped), RMSNorm $\gamma \ge 0$, non-negative positional embeddings, thresholded ReLU $\text{ReLU}(x W^T - \tau)$ ($\tau \ge 0$) so activations stay strictly $\ge 0$ without collapsing to linearity.
  3. `semi_nonnegative` — Signed embeddings/attention (preserving inhibition/routing) + strictly non-negative sparse MLP features $h \ge 0$ (with L1 sparsity) and non-negative additive MLP output weights $W_{\text{down}} \ge 0$.
  4. `completely_positive` — Completely positive matrix cone factorization: QK kernel $B_{qk} B_{qk}^T$, VO operator $B_{vo} B_{vo}^T$, and symmetric thresholded CP MLP $\text{ReLU}(x B - \tau) B^T$ with $B \ge 0, \tau \ge 0$ (local Jacobian $B_S B_S^T \in \mathcal{CP}_d$).
- **Training Objective:** Progressive layer dropout + weighted multi-exit cross-entropy at **every layer** $\ell = 1 \dots 8$, trained on a blend of real `TinyStories` text + structured multi-tier/multi-domain curriculum (compact 4,096-vocab ByteLevel BPE tokenizer).
- **What We Measure:**
  - Strict verification of constraint invariants (`% negative weights`, `% negative activations`).
  - Per-layer exit validation perplexity ($\ell = 1 \dots 8$) for all 4 architectures.
  - Per-layer accuracy on Alphabets, Arithmetic, Facts, Fact-Free Logic, and Specialized Domains.
  - Neuron activation sparsity and mean concept selectivity (monosemanticity proxy).
- **Colab Runtime Estimate:** ~6–12 min total for all 4 models on L4/A100 (~18–25 min on T4).

### Experiment 3 — Selective Capability Gating (Depth Gating + Positive Circuit Ablation)
- **Inputs:** The 4 trained checkpoints from Experiment 2.
- **What We Measure:**
  1. **Neuron/Circuit Ablation Sweep:** Identify the top `p ∈ {1%, 2%, 5%, 10%, 20%}` neurons most selective for `domain_drone` (benign aerodynamics/telemetry), mask them out, and compare:
     - Target-domain NLL increase (gating effectiveness)
     - General-language & control-domain NLL increase (collateral damage)
     - Random-neuron ablation control
  2. **Depth Gating Curve:** Measure basic skill retention vs. specialized domain retention across exit depths `1..8`.
  3. **Pareto Plot:** Directly tests whether `strictly_positive`, `semi_nonnegative`, or `completely_positive` achieves cleaner capability isolation than `baseline`.
- **Colab Runtime Estimate:** ~1–2 min on any Colab GPU.

---

## Expected Outputs & Artifacts (Saved to `results/` + Optional Google Drive Sync)
- `results/exp1_real_llm_results.json` + `exp1_layer_emergence.png` + `exp1_neuron_selectivity.png`
- `results/exp2_matrix_results.json` + `exp2_training_and_exits.png` + `exp2_tier_by_layer.png`
- `results/exp3_gating_results.json` + `exp3_gating_pareto.png`
- `results/summary_report.md` (auto-generated experiment report summarizing what worked and what collapsed)
