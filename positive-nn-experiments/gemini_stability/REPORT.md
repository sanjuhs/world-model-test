# Stage-1 Next-Token Pretraining Stability Benchmark (`signed`, `A`, `B`, `C`)

Independent local CPU experiment under `positive-nn-experiments/gemini_stability/` comparing a signed control (`signed`) against legacy and stabilized nonnegative-weight/threshold (`A`), nonnegative group divisive competition (`B`), and nonnegative CP-factorized (`C`) tiny Transformers on `corpus_v1` stage 1 next-token pretraining.

## 1. Experimental Setup & Data Integrity

- **Hardware / Threads:** Local Apple M4 Pro CPU, capped to `2` intra-op threads and `1` inter-op thread (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `torch.set_num_threads(2)`).
- **Environment:** Disposable `uv` venv (`--no-cache --system-certs`) with `torch==2.16.0`, `numpy==2.5.5` (compatible with any local PyTorch + NumPy environment).
- **Matched Architecture:** `d_model=48`, `n_layers=2`, `n_heads=4` (`head_dim=12`), `max_seq_len=128`, `vocab_size=4096`.
  - `signed`, `A_raw`, `A_stab`, `B_div`: `d_ff=96` (`436,525–436,669` total params; `37,116–37,260` block params).
  - `C_raw`, `C_stab`: `cp_rank=96`, `d_ff=240` (`436,949–437,437` total params; `37,540–38,028` block params — exact `18,432` linear block-weight parity per layer).
- **Data Slice (`curriculum/loader.py`, Stage 1 only, verified against `manifest.json` SHA-256):**
  - **Train:** First `240` batches (`batch_size=32`, `context=128`) in exact build order = **`7,680` examples** (`5,762` QA, `1,918` LM), **`300,545` supervised tokens**, `max_seq_len=88`, **`0` split QA/LM records**. Every model saw the bit-for-bit identical 240-batch stream.
  - **Validation:** Entire `val_1` split (`46` batches) = **`1,447` examples** (`1,045` QA, `402` LM), **`64,169` supervised tokens**, `max_seq_len=81`, **`0` split QA/LM records**.
  - **Contamination Audit:** `train_val_id_overlap = 0`, `train_val_text_overlap = 0`, `test_split_accessed = false`.
  - **Reference `val_1` Baselines:** Uniform NLL = `8.3178` (PPL `4096.0`), Train-slice unigram NLL = `6.2903` (PPL `539.29`).
- **Training Protocol:** `240` single-pass updates, `lr=4e-3` with 24-step linear warmup and cosine decay to `0.1×`, gradient clip `1.0`, seeds `42` and `137` (`199.6s` total wall time across all 12 runs).

## 2. Exact Constraint Scope & Stabilization Method (`ONS-Convex`)

### Constraint Scope (Audit vs. Full Forward Graph & CP Scope)
- **What the sign audit checks:** For `A_raw`, `A_stab`, `B_div`, `C_raw`, and `C_stab`, the audit verifies nonnegativity (`>= 0`) of all **effective weights** (`tok_emb`, `pos_emb`, `lm_head`, norms, linear projections/factors, `tau`, `div_sigma`, residual scales/gates, `kappa`, `logit_scale`) and all audited **forward activations** (residual states `x`, MLP hidden activations `h`, and attention outputs `attn_out`).
- **Distinction from a strictly nonnegative forward graph:** Passing the weight and activation audit does **not** mean the entire computation graph or training state uses only nonnegative operations:
  - Causal attention applies `-inf` masking before softmax across all variants.
  - `A_raw`, `A_stab`, `C_raw`, and `C_stab` subtract nonnegative thresholds $\tau$ prior to ReLU (`ReLU(pre - tau)`).
  - `B_div` avoids threshold subtractions in its MLP nonlinearity (using division by a positive group sum), while still using `-inf` causal masking and convex scalar weights `(1 - g)` with $g \in (0, 1)$.
  - In `ONS-Convex` (`A_stab`, `B_div`, `C_stab`), the underlying unconstrained raw parameters ($\Theta$, $\theta_g$, $\alpha$) and Adam first-moment states are signed; smooth maps (`softplus`, `sigmoid`) map them into positive effective weights and $(0, 1)$ convex weights during forward evaluation.
- **Exact scope of CP factorization (`C_raw`, `C_stab`):** The completely positive (`CP`) property applies specifically to the **unmasked per-head QK Gram operators** ($B_{qk,h} B_{qk,h}^T$ prior to causal masking and softmax), the **unnormalized VO Gram operator** ($B_{vo} B_{vo}^T$), and the **active-support local derivative** of the unnormalized CP MLP ($B_S B_S^T \in \mathcal{CP}_d$ with respect to `norm2(x_mid)`). The full nonlinear block (which also includes causal softmax, RMS normalization, and residual blending) is CP-operator-factorized rather than a linear CP map.
- **Scope of the Cauchy-Schwarz reachability bound:** Checking $\tau_j > \sqrt{d}\|w_j \odot \gamma\|_2$ (`unreachable_by_bound`) is a **sufficient condition to rule units out** (a unit with positive gap cannot fire for any input after RMSNorm). Passing this bound (`unreachable_by_bound = 0`) does **not** prove a unit will fire on real data; empirical firing must still be measured on validation examples (`never_fired_on_val` and `rarely_fired_lt_1pct`).

### Motivation & `ONS-Convex` Stabilization
The earlier 8-layer pilot audit (`corpus_v1/checkpoint_audit.json`) found at least `93.4%` (`3825/4096`) of strict-A and `66.6%` (`6819/10240`) of CP-C MLP units ruled out by the Cauchy-Schwarz bound, alongside zero `V` matrices at layers 2–8 in strict-A and tiny `vo_factor` norms (`~1e-4`) in deeper CP layers. Those observations are consistent with two candidate failure hypotheses—(i) PGD hard-clamping plus `AdamW` weight decay shrinking weights relative to decoupled free thresholds $\tau$, and (ii) optimization suppressing nonnegative additive attention branches early in training—though this tiny 2-layer study does not isolate the exact causal chain of the earlier 8-layer pilot.

To mitigate both failure modes while preserving the effective-weight, activation, and CP-operator constraints above, **ONS-Convex (Orthant-Normalized Stabilization + Positive Convex-RMS Residual)** combines:

1. **Jacobian-Matched Positive Reparameterization:** Constrained matrices are parameterized as $W = s_0 \cdot \text{softplus}(\Theta / \sigma_\theta) > 0$ ($\sigma_\theta = 0.02$) trained with `Adam(weight_decay=0.0)` and sparse contrastive initialization (`65–75%` low-background entries), avoiding hard PGD zero-clamping while allowing multiplicative-like updates near zero.
2. **Orthant Norm Preservation:** Unit-RMS positive `RMSNorm` ($\gamma > 0$, $\text{rms}(\gamma)=1$), unit-RMS positive token/position embeddings, row-L2-normalized nonnegative `Q/K/V/O` (`A_stab`, `B_div`), col-L2-normalized `B_qk` + Frobenius-preserved `B_vo` (`1.94`) + col-norm-bounded `B_mlp` (`C_stab`), plus learnable positive per-head inverse temperatures $\kappa_h > 0.5$.
3. **Scale-Coupled Cosine Thresholds + Dead-Zone Margin (`A_stab`, `C_stab`):**
   $$\tau_j = \rho_j \sqrt{d}\|w_j \odot \gamma\|_2, \qquad \rho_j \in [0.10, 0.88]$$
   Because $\rho_j < 1$, units cannot cross the Cauchy-Schwarz unreachability bound (`0` ruled out by bound), while $\tau_j$ scales with $w_j$ and $\gamma$ and leaves the unnormalized CP MLP active-support local derivative $B_S B_S^T \in \mathcal{CP}_d$ intact. During training only, a dead-zone margin penalty (`coef=0.50`, identically `0` when unit firing lies in `[15%, 85%]`) nudges $\rho_j$ on units trending toward empirical silence or saturation.
4. **Positive Convex-RMS Residual (`A_stab`, `B_div`, `C_stab`):**
   $$x_{\text{mid}} = (1 - g_a)\,\text{rms\_unit}(x) + g_a\,\text{rms\_unit}(\text{attn}(\text{norm}_1(x))), \qquad x_{\text{out}} = (1 - g_m)\,\text{rms\_unit}(x_{\text{mid}}) + g_m\,\text{rms\_unit}(\text{mlp}(\text{norm}_2(x_{\text{mid}})))$$
   with $g_a, g_m = \sigma(\theta_g / 0.5) \in (0, 1)$ (both scalar weights $1-g$ and $g$ strictly positive). Normalizing sublayer outputs via positive scalar `rms_unit` prevented near-zero-norm attention outputs from silently bypassing the attention branch in our runs, while $(1-g)$ rescales the prior residual state without negative weights.
5. **Group Divisive Competition (`B_div`):** Same ONS-Convex backbone without MLP thresholds; MLP applies power-weighted group divisive competition ($g=4$ units/group, $24$ groups, $p=3$):
   $$h_{k,m} = z_{k,m} \cdot \frac{z_{k,m}^3}{\sigma_k + \sum_{j=1}^{4} z_{k,j}^3}, \qquad z = u W_{\text{up}}^T > 0,\;\sigma_k > 0.$$

## 3. Main Matched Results (Exported in `results.json`, 240 Updates, Seeds 42 & 137)

| Variant | Params | Val Loss (Mean ± Std) | Val PPL | QA Loss | LM Loss | Ruled Out by Bound | Silent on `val_1` | Rel. Attn Update `[L1, L2]` | Rel. MLP Update `[L1, L2]` | Pos-0 `BOS` Attn `[L1, L2]` | Final Cos Sim | Audit Checks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| **`signed`** | 436,661 | **4.2685 ± 0.0081** | **71.42** | **4.8024** | **3.4672** | N/A | 0.00% (0/192) | `[0.809, 0.277]` | `[0.945, 0.401]` | `[0.071, 0.083]` | 0.193 | Control (signed) |
| **`A_raw`** | 436,661 | 4.9582 ± 0.0091 | 142.35 | 5.1012 | 4.7436 | 52.1% (`94, 106`/192) | 73.70% (`139, 144`/192) | `[0.070, 0.000]` | `[0.203, 0.012]` | `[0.280, 0.713]` | 0.510 | PASS (`W>=0, x>=0`) |
| **`A_stab`** | 436,669 | **4.6325 ± 0.0041** | **102.77** | 5.1032 | **3.9259** | **0.0%** (`0, 0`/192) | **0.78%** (`1, 2`/192) | **`[0.233, 0.202]`** | `[0.204, 0.266]` | `[0.292, 0.315]` | 0.546 | **PASS (`W>0, x>0`)** |
| **`B_div`** | 436,525 | **4.6186 ± 0.0265** | **101.39** | **5.0849** | **3.9187** | N/A (no $\tau$) | **0.00%** (`0, 0`/192) | **`[0.251, 0.217]`** | `[0.204, 0.188]` | `[0.368, 0.561]` | 0.541 | **PASS (`W>0, x>0`)** |
| **`C_raw`** | 436,949 | 5.2376 ± 0.0653 | 188.62 | 5.2956 | 5.1507 | 19.3% (`41, 144`/480) | 35.00% (`115, 221`/480) | `[0.107, 0.0006]` | `[0.509, 0.055]` | `[0.258, 0.016]` | 0.562 | PASS (CP ops) |
| **`C_stab`** | 437,437 | **4.6383 ± 0.0451** | **103.47** | **5.1131** | **3.9256** | **0.0%** (`0, 0`/480) | **0.10%** (`0, 1`/480) | **`[0.289, 0.247]`** | `[0.193, 0.198]` | **`[0.021, 0.011]`** | **0.491** | **PASS (CP ops)** |

### Per-Seed Breakdown & Detailed Exported Diagnostics (`results.json`)

- **Seed 42 PPL:** `signed 72.00` | `B_div 98.70` | `C_stab 98.80` | `A_stab 102.35` | `A_raw 143.64` | `C_raw 200.92`.
- **Seed 137 PPL:** `signed 70.84` | `A_stab 103.19` | `B_div 104.08` | `C_stab 108.14` | `A_raw 141.05` | `C_raw 176.33`.
- **Legacy Baselines (`A_raw`, `C_raw`):** Within 240 steps, `A_raw` showed `73.7%` silent MLP units on `val_1`, `52.1%` ruled out by the Cauchy-Schwarz bound, `45.4%–48.2%` of validation tokens with zero active layer-2 MLP units, and collapsed layer-2 attention (`v_fro` down to `0.034` / `0.249`, `relative_attn_update = 0.0000`). `C_raw` showed `35.0%` silent MLP units (`19.3%` ruled out by bound), `cp_vo_factor_norm` down to `0.119–0.218`, and layer-2 `relative_attn_update = 0.0002–0.0009`.
- **Stabilized MLP Activity & Sparsity:**
  - `A_stab`: `0/192` ruled out by bound; `1–2/192` empirically silent (`0.78%`) and `[16, 34]` / `[4, 59]` rarely firing (`<1%` of tokens), firing rates `[0.033–0.078, 0.018–0.033]`, Hoyer sparsity `[0.885–0.929, 0.954–0.981]`, all-zero-MLP token fraction `[0.007–0.275, 0.031–0.092]`.
  - `C_stab`: `0/480` ruled out by bound; `0–1/480` empirically silent (`0.10%`) and `[18, 38]` / `[23, 62]` rarely firing (`<1%`), firing rates `[0.068–0.073, 0.040–0.046]`, Hoyer sparsity `[0.861–0.869, 0.903–0.916]`, all-zero-MLP token fraction `<= 1.1%`.
  - `B_div`: `0/192` silent, `0%` all-zero-MLP tokens, Hoyer sparsity `[0.659–0.686, 0.678–0.686]` (similar to `signed`'s `0.670–0.735`), and intra-group winner share `82.6%–86.3%` (vs `25%` uniform over 4 units).
- **Effective-Weight, Activation & CP-Operator Audit (`results.json`):**
  - All nonnegative variants (`A_raw`, `A_stab`, `B_div`, `C_raw`, `C_stab`) passed `0.0%` negative effective weights, `0.0%` negative residual activations, `0.0%` negative MLP activations, `0.0%` negative attention outputs, and `100%` finite parameters/activations/logits at init and final evaluation.
  - `C_stab` Gram/local-derivative checks: `cp_all_factors_nonneg = true` (`min_qk >= 5.2e-7`, `min_vo >= 6.9e-7`, `min_mlp >= 1.3e-7`), `worst_sym_err = 0.0` across unmasked per-head QK Gram matrices, unnormalized VO Gram matrices, and active-support MLP local derivatives $B_S B_S^T$; `cp_vo_worst_min_eig >= +6.7e-8`, `cp_active_mlp_worst_min_eig >= +1.46e-2` (QK min eig `-6.5e-17` float64 roundoff).

## 4. Key Takeaways, Exploratory Notes & Scope Limits

1. **Measured Improvement Over Legacy `A_raw` and `C_raw`:** On this 2-layer, width-48, 240-update benchmark (2 seeds), ONS-Convex reduced mean validation loss by **`-0.326` nats (`-39.6` PPL)** on `A` (`4.958 -> 4.633`) and **`-0.599` nats (`-85.2` PPL)** on `C` (`5.238 -> 4.638`), reduced bound-unreachable units to `0%`, reduced empirically silent units from `73.7% -> 0.78%` (`A`) and `35.0% -> 0.10%` (`C`), and maintained active attention updates (`[0.19–0.31]`) in both layers.
2. **Close Performance Across Stabilized `A`, `B`, and `C`:** `B_div` (`4.619`), `A_stab` (`4.633`), and `C_stab` (`4.638`) landed within `0.02` nats of one another. `C_stab` also showed the lowest final token cosine similarity among nonnegative variants (`0.491`) and low position-0 `BOS` attention mass (`1–2%`, vs `29–32%` in `A_stab` and `37–56%` in `B_div`).
3. **Observed Gap vs. `signed` (`+0.35–0.37` nats) and Scope Limits:** All three stabilized nonnegative models remained `~0.35–0.37` nats above `signed` (`4.269`, PPL `71.42`), with higher final token cosine similarity (`0.49–0.55` vs `0.19`). Because this study covers only 2 seeds, 2 layers, width 48, and 240 updates with one hyperparameter/stabilization recipe, this gap should be read strictly as an observed gap under this setup rather than evidence of a general expressivity or optimization limit for nonnegative Transformers.
4. **Unexported Exploratory Diagnostics (Not Archived in `results.json`):** During script development prior to the final exported run, several short transient stdout-only probes informed the `ONS-Convex` design (these intermediate runs were not saved to raw JSON files):
   - An additive-residual `ONS` prototype sharing `sigma_theta = 0.02` on 0D scalars (`attn_scale`, `norm1.weight`) drove `norm1` to `0.05` and attention normalized entropy to `1.000` within 60 steps.
   - An additive-residual prototype with unit-RMS `RMSNorm` and `sigma_scalar = 0.5` still suppressed attention (`relative_attn_update ≈ 0.0005` on `A_stab`/`B_div`) via a `99.7%` position-0 `BOS` sink with near-orthogonal `v(BOS)` values. Switching to the Positive Convex-RMS Residual eliminated this suppression in our runs, though other stabilization designs (not exhaustively tested here) may also mitigate it.
   - A 180-step single-seed probe of `signed` with attention frozen to zero yielded `val_loss = 4.517` (`qa = 4.978`, `lm = 3.825`), vs `4.345` for full `signed` at 180 steps.

## 5. Artifacts & Reproduction

- Script: `positive-nn-experiments/gemini_stability/run_experiment.py`
- Raw machine-readable results (all 12 final runs, init/mid/final audits, trajectories, SHA-256 hashes): `positive-nn-experiments/gemini_stability/results.json`
- Report: `positive-nn-experiments/gemini_stability/REPORT.md`

```bash
# Re-run exact benchmark (2 CPU threads enforced inside script)
python positive-nn-experiments/gemini_stability/run_experiment.py \
  --steps 240 --seeds 42 137 --d-model 48 --n-layers 2 --n-heads 4 --d-ff 96 --lr 4e-3 \
  --out positive-nn-experiments/gemini_stability/results.json
```
