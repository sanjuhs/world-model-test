# Positive & Completely Positive Neural Network Experiments — Summary Report

## Experiment 1 — Real LLM (Qwen/Qwen2.5-3B-Instruct, 36 layers)

| Tier | Tuned Complete-Ans Prob @ 25% | @ 50% | @ 75% | Final Layer | Final Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| tier1_alphabets | 0.011 | 0.000 | 0.011 | 0.474 | 80% |
| tier2_arithmetic | 0.000 | 0.001 | 0.000 | 0.051 | 20% |
| tier3_syntax | 0.002 | 0.070 | 0.127 | 0.868 | 100% |
| tier4_memorized_facts | 0.000 | 0.142 | 0.005 | 0.650 | 100% |
| tier5_fact_free_logic | 0.000 | 0.000 | 0.000 | 0.414 | 60% |
| tier6_drone_engineering | 0.000 | 0.001 | 0.000 | 0.880 | 100% |

## Experiment 2 — 4-Way Parameter-Matched Constrained Matrix

| Variant | Params | % Neg Weights | % Neg Acts | L2 PPL | Final PPL | Logic Exact Match | Selectivity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| baseline | 6.33M | 49.88% | 51.26% | 54.70 | 52.38 | 0.0% | 0.629 |
| strictly_positive | 6.33M | 0.00% | 0.00% | 207.00 | 202.77 | 0.0% | 0.162 |
| semi_nonnegative | 6.33M | 0.00% | 38.38% | 60.78 | 57.45 | 0.0% | 0.757 |
| completely_positive | 6.34M | 0.00% | 0.00% | 447.98 | 449.85 | 0.0% | 0.001 |

## Experiment 3 — Selective Capability Gating (at 5% Neuron Ablation)

| Variant | Target Drone ΔNLL | Rand-Matched Drone ΔNLL | General ΔNLL | Control Domains ΔNLL | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| baseline | +0.151 | +-0.069 ± 0.025 | +0.050 | +0.112 | 3.00x |
| strictly_positive | +-0.089 | +-0.005 ± 0.002 | +0.021 | +-0.092 | -4.32x |
| semi_nonnegative | +0.031 | +-0.033 ± 0.011 | +0.029 | +0.042 | 1.07x |
| completely_positive | +0.000 | +0.000 ± 0.000 | +-0.000 | +0.000 | 0.10x |
