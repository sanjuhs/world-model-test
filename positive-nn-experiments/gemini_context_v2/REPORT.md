# Mechanistic Audit: Why `C` Benefits from Shuffling and Underuses Earlier Context

**Model / Effort:** Gemini Neon (Extra High)  
**Scope:** Read-only audit of 15 frozen 8-layer (`width=64`, `s4`) `positive_lab` checkpoints (`growing64` & `mixed64` for `C` and `signed`; `tied64` for `tied_B`; seeds `101, 202, 303`) on `corpus_v1` **VALIDATION splits only** (`val_1..val_4`; `test_*` never opened).  
**Runtime / Controls:** CPU only, `1` intra-op / `1` inter-op thread, project `.venv` (`torch 2.8.0`, `numpy 2.2.6`), `440.9s` total, zero weight updates, zero edits outside `positive-nn-experiments/gemini_context_v2/`.

## Executive Findings (Hypotheses Distinguished)

1. **Why `C` (and `tied_B`) underuse earlier context — NOT distance myopia and NOT a `BOS` sink:**
   - **Refuted (Myopia / `BOS` sink):** Across layers 2–8 (`pos >= 9`), `growing64:C`, `mixed64:C`, and `tied_B` actually place **`50%–79%`** of attention mass on **earlier non-`BOS` tokens (`d >= 9`)** (`mean_dist_non_bos = 18–26` tokens, comparable to `signed`'s `57%–70%` and `20–25`), only **`0.1%–12%`** on `d = 1`, and only **`0.6%–6.5%`** on `BOS` (less than `signed`'s `2%–31%`). Masking `BOS` (`no_bos`) barely affects `C` (`+0.024` / `-0.005` nats vs `signed` `+0.128` / `+0.139`).
   - **Supported (Symmetric nonnegative content-routing collapse + distance-bias dominance):** Because `C` and `tied_B` use symmetric nonnegative `q = k`, pairwise query cosine jumps to **`0.80–0.89`** in layers 2–6 (vs `0.29–0.38` in `signed`), crushing within-row `std(content_logits)` to `0.70–1.07` while `std(bias_logits)` grows to `1.62–2.08`. Content share of attention logit variance collapses to **`10%–27%`** in layers 2–6 (`~30–33%` mean across L1–L8, vs **`92%–93%`** in `signed`), and `KL(a || a_bias_only)` drops to `0.16–0.30` nats (vs `1.1–1.5` in `signed`).
   - **Supported (Rank-1 positive-orthant `att_update` washout):** Even though `C` attends broadly to `d >= 9`, its attention output `att_update` collapses to nearly a **single shared positive vector** across tokens in layers 2–8 (`attCos = 0.996–1.000`, centered effective rank **`1.2–3.6`** in `growing64:C` and **`1.3–2.1`** in `tied_B`, vs **`10.0–16.3`** in `signed` layers 1–7).
   - **Surgical counterfactual confirmation (`avg_earlier_ge5` vs `horizon_d4`):** Keeping `d <= 4` weights and total `d >= 5` mass exact while redistributing `d >= 5` mass uniformly (`avg_earlier_ge5`) costs `signed` **`+0.540` to `+0.587` nats** (destroying `85%` of `last-4` gain), but costs `C` only **`+0.148` to `+0.193` nats** (`3–4×` less). Hard truncation `horizon_d4` still costs `C` `+0.667–0.701` nats not because of selective earlier retrieval, but because removing the diffuse `d >= 5` positive average shifts the residual distribution—confirmed by `horizon_d4_plus_bos`, which **helps** `signed` (`+2.00 -> +1.27`) yet **worsens** `C` (`+0.67 -> +0.92`).
   - **Shared CP-backbone effect (`C` vs `tied_B`):** `tied_B` (identical tied symmetric CP shapes, divisive competition instead of `tau` subtraction) exhibits the same content-collapse (`cShare 17%–50%` in L2–L8), rank-`1.3–2.1` `att_update`, and small `avg_earlier_ge5` cost (`+0.174`), with worse pooled CE (`4.630` vs `4.463`) and lower hidden rank (`8.2` vs `16.9`), though slightly higher `last-8` gain (`0.0208`, mostly seed 101 at `0.0400`, vs `C`'s `0.0039`).

2. **Why `mixed64` shuffling improves `C` — Local/early-lesson recovery & short-range (`2–4` token) calibration, NOT long-range context:**
   - **Refuted (Longer-range context recovery):** Shuffling **lowered** `C`'s `last-4` matched-prefix gain on **3/3 seeds** (`0.0410 -> 0.0335`, `-0.0075` nats), left `last-8` gain near zero (`0.0039 -> 0.0033`), and **reduced** `avg_earlier_ge5` sensitivity on **3/3 seeds** (`+0.193 -> +0.148`).
   - **Supported (Short-range `2–4` token context + early-layer / early-lesson preservation):**
     1. **Lesson-recency & prose concentration:** `mixed64:C` improves validation CE on lessons 1–3 (`L1 -0.073`, `L2 -0.116` on 3/3 seeds, `L3 -0.068`) while worsening lesson 4 (`+0.090` on 3/3 seeds). All pooled gain comes from **`lm` prose (`3.816 -> 3.677`, `-0.139` nats)** while `qa` is unchanged (`4.888 -> 4.886`) and `writing` worsens (`+0.338`). Note: on pooled validation, seed `202` was `+0.039` worse (`s101 -0.104`, `s303 -0.061`, mean `-0.042`).
     2. **Immediate (`last-1`, i.e., `2–4` token) context boost via distance-bias + Layer 1–4:** `mixed64:C` increased `last-1` gain on **3/3 seeds** (`0.2653 -> 0.3148`, **`+0.0495` nats**, `2.2×` larger than `mixed64:signed`'s `+0.0220`), concentrated in lessons 1–3 (`+0.074 / +0.056 / +0.055`, vs `+0.009` on L4). Layer 1 exit CE alone improved **`-0.239` nats** (`5.065 -> 4.826`), layers 1–4 shifted more attention mass into `d = 1..4` (especially L4: `5.3% -> 34.3%`), and `last-1` gain under `zero_content` (bias-only) rose `+0.067` (`0.161 -> 0.228`) while `zero_bias` stayed flat (`0.124 -> 0.122`).
     3. **Tighter EMA threshold alignment across lessons:** In `mixed64:C`, MLP preactivation-to-threshold mismatch `rmse(z_mean, tau)` dropped more than **2×** across all four lessons (`0.078–0.087 -> 0.032–0.044`; `mean(z - tau)` from `+0.048..+0.053` to `+0.009..+0.023`), yielding sparser firing (`42%–44%` vs `50%`) and slightly higher deep hidden rank (`19.3–21.5` vs `16.9–19.6`).

---

## 1. Validation & Matched-Prefix Summary (All 4,225 Validation Records, 256,834 Targets)

All 8 `val_{1..4}.{bin,jsonl}` hashes matched `manifest.json`. All 15 checkpoints passed forward parity (`max |Δlogit| < 1e-4`), exact `growing64` parity against frozen `context_check` and `long_context` (`< 1e-4`), exact `0.0` stage-1 train suffix-control gains (`last-1/4/8`), and exact `0.0` `noop_mask` counterfactual ΔCE.

| Group (3 seeds) | Full Val CE (PPL) | L1 / L2 / L3 / L4 CE | `lm` / `qa` / `writing` CE | `last-1` Gain | `last-4` Gain | `last-8` Gain |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: |
| **`growing64:C`** | 4.4631 (86.83) | `4.645 / 4.442 / 4.392 / 4.374` | `3.816 / 4.888 / 4.972` | 0.2653 | 0.0410 | 0.0039 |
| **`mixed64:C`** | **4.4214 (83.30)** | `4.572 / 4.326 / 4.324 / 4.464` | `3.677 / 4.886 / 5.310` | **0.3148** | 0.0335 | 0.0033 |
| *Paired Δ (`mix - grow` C)* | *-0.0418 (2/3)* | *-0.073 / -0.116 / -0.068 / +0.090* | *-0.139 / -0.001 / +0.338* | *+0.0495 (3/3)* | *-0.0075 (0/3)* | *-0.0006 (2/3)* |
| **`growing64:signed`** | 3.9804 (53.54) | `4.256 / 3.940 / 3.827 / 3.898` | `2.905 / 4.682 / 4.868` | 0.9524 | 0.2856 | 0.1835 |
| **`mixed64:signed`** | **3.9546 (52.19)** | `4.218 / 3.904 / 3.750 / 3.946` | `2.824 / 4.685 / 4.977` | **0.9744** | 0.2856 | 0.1789 |
| *Paired Δ (`mix - grow` signed)* | *-0.0258 (3/3)* | *-0.038 / -0.036 / -0.077 / +0.048* | *-0.081 / +0.003 / +0.109* | *+0.0220 (3/3)* | *+0.0000 (1/3)* | *-0.0046 (1/3)* |
| **`tied64:tied_B`** | 4.6303 (102.66) | `4.873 / 4.604 / 4.526 / 4.519` | `3.825 / 5.160 / 5.237` | 0.2511 | 0.0500 | 0.0208 |

*Per-seed full-val CE:* `growing64:C` `4.519 / 4.444 / 4.427`; `mixed64:C` `4.415 / 4.483 / 4.366`; `growing64:signed` `3.987 / 3.984 / 3.970`; `mixed64:signed` `3.924 / 3.971 / 3.969`; `tied64:tied_B` `4.570 / 4.633 / 4.688`.

---

## 2. Layer-by-Layer Attention & Representation Geometry (Stratified 600-Record Sample, `pos >= 9`)

Common validation sample: first 150 records per lesson (`val_1..val_4`) = `600` records (`637` windows, `38,321` targets; `27,828` targets at `pos >= 9`). Values average 3 seeds and both heads per layer.

| Group | Layer | Exit CE | `d=1` | `d=2–4` | `d=5–8` | `d>=9` (non-`BOS`) | `BOS` | `KL(a\|\|bias)` | `stdC / stdB` | Content Share | `xCos` | `attCos` | `xRank` | `attRank` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`growing64:C`** | L1 | 5.065 | .257 | .301 | .142 | .294 | .006 | 0.733 | `1.50 / 1.21` | 60.5% | .713 | .846 | 22.0 | 10.3 |
| | L2–4 | 4.532 | .043 | .033 | .291 | .599 | .034 | 0.165 | `0.72 / 2.05` | **11.6%** | .851 | **.999** | 20.9 | **1.5** |
| | L5–6 | 4.400 | .016 | .099 | .147 | .689 | .050 | 0.293 | `0.92 / 1.69` | 23.0% | .889 | **1.000** | 19.4 | **2.0** |
| | L7–8 | 4.436 | .023 | .047 | .162 | .733 | .036 | 0.411 | `1.11 / 1.17` | 48.5% | .895 | **1.000** | 17.6 | **3.3** |
| **`mixed64:C`** | L1 | **4.826** | .299 | .247 | .118 | .328 | .009 | 0.776 | `1.54 / 1.16` | 63.7% | .709 | .854 | 20.4 | 8.5 |
| | L2–4 | **4.385** | .038 | **.148** | .299 | .486 | .029 | 0.203 | `0.77 / 1.94` | **14.1%** | .844 | **.998** | 21.1 | **1.9** |
| | L5–6 | **4.325** | .063 | .089 | .186 | .625 | .039 | 0.385 | `1.04 / 1.74` | 26.4% | .877 | **1.000** | 21.4 | **3.7** |
| | L7–8 | 4.410 | .015 | .049 | .142 | .760 | .036 | 0.462 | `1.11 / 1.02` | 54.0% | .872 | **1.000** | 19.7 | **4.6** |
| **`growing64:signed`** | L1 | 4.502 | .202 | .179 | .129 | .460 | .030 | 1.506 | `2.30 / 0.70` | **91.5%** | .212 | .492 | 32.8 | **12.7** |
| | L2–4 | 4.043 | .103 | .166 | .155 | .509 | .066 | 1.266 | `2.17 / 0.77` | **87.7%** | .249 | .873 | 29.7 | **14.0** |
| | L5–6 | 3.956 | .024 | .085 | .150 | .639 | .103 | 1.214 | `2.21 / 0.48` | **94.9%** | .236 | .992 | 26.8 | **12.0** |
| | L7–8 | 3.882 | .028 | .089 | .131 | .683 | .070 | 1.189 | `2.44 / 0.35` | **98.0%** | .266 | .989 | 21.4 | 7.6 |
| **`mixed64:signed`** | L1 | 4.469 | .177 | .182 | .136 | .480 | .025 | 1.499 | `2.22 / 0.67` | **91.6%** | .218 | .479 | 33.5 | **12.5** |
| | L2–4 | 4.071 | .090 | .177 | .150 | .467 | .115 | 1.257 | `2.13 / 0.81` | **86.3%** | .256 | .895 | 30.7 | **11.5** |
| | L5–6 | 3.965 | .017 | .072 | .127 | .645 | .139 | 1.116 | `2.31 / 0.53` | **94.5%** | .244 | .995 | 28.7 | **10.3** |
| | L7–8 | 3.876 | .015 | .056 | .077 | .587 | .267 | 1.270 | `2.50 / 0.36` | **97.6%** | .268 | .996 | 23.8 | 6.1 |
| **`tied64:tied_B`** | L1 | 5.367 | .230 | .209 | .118 | .429 | .014 | 0.910 | `1.60 / 0.99` | 72.5% | .600 | .725 | 20.3 | 7.3 |
| | L2–4 | 4.765 | .018 | .084 | .153 | .712 | .032 | 0.423 | `1.19 / 1.51` | **39.3%** | .774 | .951 | 12.1 | **1.9** |
| | L5–6 | 4.753 | .008 | .063 | .154 | .730 | .047 | 0.353 | `1.03 / 1.77` | **26.8%** | .821 | .991 | 11.3 | **1.6** |
| | L7–8 | 4.698 | .149 | .130 | .146 | .565 | .011 | 0.611 | `1.40 / 1.45` | 48.4% | .838 | .989 | 9.5 | **1.6** |

*(Exact per-layer rows for all 8 layers and per-head breakdowns are in `results.json`.)* Note that `growing64:C` and `mixed64:C` both reach their best exit CE at **layer 5** (`4.393` and `4.287`) and regress slightly at layers 6–8 (`4.436` / `4.416`), whereas `signed` keeps improving through layer 7 (`3.808` / `3.811`).

---

## 3. Frozen Causal Counterfactual Interventions (600-Record Stratified Sample, 38,321 Targets)

Entries show mean $\Delta\text{CE}$ (`intervention - clean`, in nats; positive = worse) across 3 seeds, followed by the matched-prefix gain (`last-1 / last-4` on the same 600-record sample) remaining under the intervention.

| Intervention | `growing64:C` ΔCE | `mixed64:C` ΔCE | `growing64:signed` ΔCE | `mixed64:signed` ΔCE | `tied64:tied_B` ΔCE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `noop_mask` (null control) | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0000** |
| `zero_content` (bias-only attn) | +0.552 | +0.546 | **+1.233** | **+1.145** | +0.489 |
| `zero_bias` (content-only attn) | +0.379 | +0.419 | +0.504 | +0.458 | +0.326 |
| `avg_earlier_ge5` (uniform on `d>=5`) | **+0.193** | **+0.148** | **+0.587** | **+0.540** | **+0.174** |
| `horizon_d8` (mask `d>=9`) | +0.300 | +0.352 | +0.944 | +1.000 | +0.319 |
| `horizon_d4` (mask `d>=5`) | +0.667 | +0.701 | +2.002 | +2.115 | +0.740 |
| `horizon_d4_plus_bos` (`d<=4` or `BOS`) | **+0.922** | **+1.043** | **+1.272** | **+1.199** | +0.833 |
| `horizon_d1` (keep `d==1` only) | +1.999 | +1.774 | +5.319 | +5.213 | +2.245 |
| `no_bos` (mask `pos=0` for `t>=2`) | +0.024 | -0.005 | +0.128 | +0.139 | +0.082 |
| `no_attention` (all 8 layers) | +2.754 | +2.001 | +2.845 | +2.581 | +5.260 |
| `no_attention_early_1_4` | +1.349 | +1.225 | **+4.116** | **+3.452** | +1.898 |
| `no_attention_late_5_8` | +0.645 | +0.418 | +0.409 | +0.544 | +1.519 |
| `no_mlp` (all 8 layers) | **+3.387** | **+3.404** | +1.829 | +2.411 | **+15.488** |

**Sample Matched-Prefix Gains (`last-1` / `last-4`) Under Key Interventions:**
- `clean`: `grow:C` `0.312 / 0.055` | `mix:C` `0.365 / 0.046` | `grow:signed` `1.007 / 0.269` | `mix:signed` `1.016 / 0.274` | `tied_B` `0.281 / 0.047`
- `zero_content`: `grow:C` `0.161 / 0.004` | `mix:C` **`0.228 / 0.004`** | `grow:signed` `0.409 / 0.020` | `mix:signed` `0.360 / 0.022` | `tied_B` `0.141 / 0.012`
- `zero_bias`: `grow:C` `0.124 / 0.032` | `mix:C` `0.122 / 0.026` | `grow:signed` `0.552 / 0.207` | `mix:signed` `0.596 / 0.218` | `tied_B` `0.135 / 0.035`
- `avg_earlier_ge5`: `grow:C` `0.234 / 0.021` | `mix:C` `0.295 / 0.012` | `grow:signed` `0.666 / 0.042` | `mix:signed` `0.642 / 0.050` | `tied_B` `0.202 / 0.011`
- `no_attention`: exact **`0.000 / 0.000`** across every checkpoint (verifying all earlier-context gain flows through attention).

---

## 4. Scope Limits & Reproducibility

- **Scope limits:** Findings apply to these 15 frozen width-64, 8-layer, 2-head checkpoints (3 seeds) trained on `corpus_v1`. Hard ablations (`horizon_d4`, `no_attention`, `no_mlp`) shift internal activations off-manifold; combining them with the mass-preserving `avg_earlier_ge5` intervention and matched-prefix permutation gains (`context_check` / `long_context`) avoids relying on raw ΔCE magnitudes alone.
- **Artifacts:**
  - Script: `positive-nn-experiments/gemini_context_v2/analyze_context.py`
  - Raw machine-readable audit (all 15 checkpoints, per-layer/per-head metrics, counterfactuals, checkpoint & data SHA-256s): `positive-nn-experiments/gemini_context_v2/results.json`
  - Report: `positive-nn-experiments/gemini_context_v2/REPORT.md`

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
PYTHONDONTWRITEBYTECODE=1 positive-nn-experiments/.venv/bin/python -B \
  positive-nn-experiments/gemini_context_v2/analyze_context.py \
  --sample-per-stage 150 --out positive-nn-experiments/gemini_context_v2/results.json
```
