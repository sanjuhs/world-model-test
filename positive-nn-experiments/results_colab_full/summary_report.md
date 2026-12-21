# Positive & Completely Positive Neural Network Experiments — Summary Report

## Experiment 1 — Real LLM (Qwen/Qwen2.5-3B-Instruct, 36 layers)

| Tier | Tuned Complete-Ans Prob @ 25% | @ 50% | @ 75% | Final Layer | Final Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| tier1_alphabets | 0.001 | 0.003 | 0.004 | 0.474 | 80% |
| tier2_arithmetic | 0.001 | 0.013 | 0.004 | 0.051 | 20% |
| tier3_syntax | 0.002 | 0.035 | 0.103 | 0.868 | 100% |
| tier4_memorized_facts | 0.000 | 0.012 | 0.003 | 0.650 | 100% |
| tier5_fact_free_logic | 0.000 | 0.000 | 0.000 | 0.414 | 60% |
| tier6_drone_engineering | 0.000 | 0.001 | 0.004 | 0.880 | 100% |

## Experiment 2 — 4-Way Parameter-Matched Constrained Matrix

| Variant | Params | % Neg Weights | % Neg Acts | L2 PPL | Final PPL | Logic Exact Match | Selectivity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| baseline | 6.33M | 49.91% | 50.65% | 17.34 | 15.82 | 0.0% | 0.584 |
| strictly_positive | 6.33M | 0.00% | 0.00% | 49.33 | 49.28 | 0.0% | 0.302 |
| semi_nonnegative | 6.33M | 0.00% | 41.15% | 16.90 | 15.14 | 0.0% | 0.780 |
| completely_positive | 6.34M | 0.00% | 0.00% | 49.06 | 48.70 | 0.0% | 0.519 |

## Experiment 3 — Selective Capability Gating (at 5% Neuron Ablation)

| Variant | Target Drone ΔNLL | Rand-Matched Drone ΔNLL | General ΔNLL | Control Domains ΔNLL | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| baseline | +-0.077 | +-0.349 ± 0.070 | +0.144 | +-0.017 | -0.53x |
| strictly_positive | +-0.001 | +-0.095 ± 0.012 | +0.000 | +-0.001 | -0.60x |
| semi_nonnegative | +-0.145 | +-0.057 ± 0.026 | +0.007 | +-0.150 | -19.69x |
| completely_positive | +0.002 | +-0.046 ± 0.003 | +0.000 | +0.002 | 1.96x |
