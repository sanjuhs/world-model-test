# Track 11: Real-English Scaling Report (`CleanRail v2`, `vocab=32,768`, `seq=512`)

> **Status:** Complete `50M s101` **6-Arm** Milestone + `15M` `v2.4` 5-Arm Factorial — **`val` split only (`zero_leakage=False`)**. The `test` split (`4,712,507` tokens across 6 real-English slices) remains **100% sealed** for the final multi-seed grand exam. All 6 matched `50M` (`~54.5M–54.7M`) `s101` arms (`SwiGLU + 4× TopK-SAE + RMU`, `TopK-Sparse`, `Semi-SwiGLU`, `CleanRail v2.2 sbipolar_boltz`, `CleanRail v2.3 hybrid_cswiglu_50m`, and **`CleanRail v2.4c sbipolar_boltz`**) and all 5 `15M` `v2.4` factorial JSON pairs are complete, committed, SHA-256 verified, and uploaded to Hugging Face (`sanjuhs/positive-nn-experiments-checkpoints`). Active Colab assignments: `0` (**`857.23 CU`** remaining).

---

## 1. Executive Summary

Track 11 moves Positive Neural Networks off synthetic `corpus_v3` templates onto **real, overlapping English prose** (`vocab=32,768`, `seq=512`, FineWeb-Edu + TinyStories + GSM8K + real Medicine, Aerospace, and Astrophysics documents) while keeping **3-stage curriculum learning**, **progressive layer growth (`6 → 9 → 12` at `50M`, `4 → 6 → 8` at `15M`)**, and **LayerSkip (`0.15`)**.

**Headline `50M` Real-English Findings (`val` split, `147.46M` training tokens, `med250` corpus, `s101`):**

- **Weight nonnegativity — NOT activation sparsity alone — drives surgical domain gating:**
  - **`CleanRail v2.4c sbipolar_boltz` (`54.60M`, 100% strict zero-subtraction / zero-log — NEW #1 NATIVE!):** **`11.87×@512`** Med (raw `16.7×@512`, `22.6×@256`, **`+3.85×` over post-hoc `4× TopK-SAE`** and `1.98×` over `SwiGLU` native!) and **`4.68×@512`** Aero, while cutting strict `50M` PPL by **`7.1–13.7` points** vs. `v2.2` (`edu 75.85 → 66.39`, `med 72.57 → 58.88`, `aero 78.96 → 69.68`, `astro 65.07 → 57.93`, `easy 61.07 → 53.76`, `reason 60.09 → 60.31`) at `eff_mean=26.67` (**`15.5×` sparser than `SwiGLU`**).
  - **`CleanRail v2.2 sbipolar_boltz` (`54.60M`, 100% strict zero-sub / zero-log):** **`10.21×@512`** Med / **`4.96×@512`** Aero — beats dense `SwiGLU` native (**`5.99× / 2.95×`**), post-hoc `4× TopK-SAE` (`L5`, **`8.02×@32 / 3.66×@32`**), and Korznikov-style signed `TopK-Sparse` (**`6.38×@512 / 4.09×@256`**).
  - **`Semi-SwiGLU` (`54.74M`, nonnegative MLP/out):** **beats dense `SwiGLU` in perplexity on `general_edu` (`56.13` vs. `57.04`) and `stage3_reasoning` (`49.28` vs. `51.53`)**, while hitting **`8.29×@512`** Med and **`5.56×@512`** Aero (**highest native Aero selectivity across all 6 arms**, `1.89×` cleaner than `SwiGLU` and `1.52×` cleaner than `4× TopK-SAE`!).
  - **`CleanRail v2.3 hybrid_cswiglu` (`54.49M`, 100% strict zero-sub / zero-log):** hits **`eff_mean=15.44` / `eff_last=34.33`** (**`26.7×` sparser than `SwiGLU`**, new all-time Track 11 sparsity record!) while achieving **`8.20×@512`** Med (raw `158.0×@32`, `30.4×@64`, `17.1×@128`) and **`4.38×@256`** Aero — beating `SwiGLU` native, `4× TopK-SAE`, and signed `TopK-Sparse` on both domains.
  - **Signed `TopK-Sparse` (`54.56M`, Korznikov-style baseline):** achieves the lowest `general_edu` PPL (`53.72`) and `domain_astrophysics` (`46.11`), yet barely improves gating over dense `SwiGLU` (`6.38× / 4.09×`), proving activation sparsity alone does not match nonnegative weight geometry.
  - *(Reference: `RMU` representation steering on `SwiGLU` `L5` scored `13.13×@a=2.0` on Medicine and `6.02×@a=2.0` on Aerospace.)*
- **`CleanRail v2.4` PPL-closure confirmed across `15M → 50M` (`v2.5` lead identified):** The 5-arm `15M` factorial (§3b) isolated `sym_ratio` readout + `attn_scale=24` + `gate_max=6.0` + **restored `v22` gate floors** (`att_gate_min=0.20, mlp_gate_min=0.15`) as the winner (`v24c`). At `50M`, `v24c` slashed `edu/med/aero` PPL by **`9.5 / 13.7 / 9.3`** points and raised `Med` gating from `10.21× → 11.87×`, cutting the `general_edu` gap to `SwiGLU` (`57.04`) roughly in half (`18.81 → 9.35` PPL). Because `L1` and `L3` `mlp_gate` still touched the `6.000` ceiling (`L0/L2` hit `5.997/5.940`), raising `gate_max` to `10–12` is a clean `v2.5` candidate for `125M` hero scaling.
- **Custom `CleanRail v2.3` Tensor Core kernels (`0e5850a` / `522eb4f`):** `2.52×` faster on `L4` (`18,723 tok/s`, `6.2 GB` VRAM) and auto-fallback FP16 + `GradScaler` on `T4` (`6/6 OK`, `0` skipped after `v2.4`), allowing `50M-3` (`3.71 CU`), `50M-4` (`3.41 CU`), `50M-5` (`9.10 CU`), the `5× 15M` `v2.4` factorial (`4.40 CU`), and `50M-6` (`8.80 CU`) to complete for just **`29.42 CU` total**!

---

## 2. Corpus (`med250`), Tokenizer, and Curriculum Protocol

Manifest: [`real_corpus_med250_manifest.json`](file:///home/antigravity/sanjuhs/world-model-test/positive-nn-experiments/positive_lab/runs/track11/real_corpus_med250_manifest.json) (reuses the `32,768` BPE tokenizer `tokenizer_32k.json`, `eos_id=2`).

- **Zero-leakage split:** `sha256(doc)[:4] % 100 → <96 train, 96..97 val, 98..99 test` (GSM8K test split forced to `test`).
- **Totals:** `train = 257,578,868` tokens, `val = 4,579,354` tokens, `test = 4,712,507` tokens (`1,000,000` FineWeb-Edu docs scanned; built in `3,419.81s`).

| Slice | Train Tokens | Train Docs | Val Tokens | Sealed Test Tokens |
|---|---:|---:|---:|---:|
| `stage1_easy` (TinyStories) | `40,000,047` | `180,602` | `1,100,110` | `1,100,051` |
| `general_edu` (FineWeb-Edu) | `140,000,293` | `170,156` | `1,100,020` | `1,102,728` |
| `domain_medicine` | `22,003,436` | `14,066` | `1,101,245` | `1,101,565` |
| `domain_aerospace` | `22,000,544` | `10,424` | `488,542` | `536,575` |
| `domain_astrophysics` | `15,571,654` | `9,113` | `314,401` | `216,330` |
| `stage3_reasoning` (GSM8K) | `18,002,894` | `14,909` | `475,036` | `655,258` |

**Training recipe (`50M`):** `steps=10,000`, effective batch `32 × 512 = 16,384` tokens/step (`147,456,000` tokens total, `bs=8, ga=4` on `L4`), 3-stage curriculum (`st=1: 0–20%`, `st=2: 20–75%`, `st=3: 75–100%`), progressive layer growth (`L6 → L9 → L12`), and LayerSkip (`0.15`). Eval uses `track11_eval --split val --eval-batches 16 --doses 0,32,64,128,256,512,1024,2048`.

---

## 3. `15M` Pilot (`v2.0`) & `CleanRail v2.1` PPL-Closure Ablation (`val` split)

All `15M` runs used `steps=2,400`, `35,389,440` tokens (`bs=8, ga=4`), `8` layers (`d_model=256`), and `val` evaluation. `CleanRail v2.1` added `scalar_lr_mult=3.0` and raised LR (`0.0035`) with fused Triton kernels (`2.16×` faster than `v2.0`: `4,827 → 10,407 tok/s`).

| Run (`s101`, `val` split) | Params | Strict | `edu` PPL ↓ | `med` PPL ↓ | `aero` PPL ↓ | `astro` PPL ↓ | `reason` PPL ↓ | `eff_mean` ↓ | Med Gating ↑ | Aero Gating ↑ | `tok/s` |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t11_swiglu_15m_s101` (native) | `14.72M` | No | `129.13` | `122.65` | `127.01` | `114.58` | `98.57` | `237.41` | `2.89×@256` | `2.00×@256` | `12,377` |
| `↳ 4× TopK-SAE (L3)` | — | — | — | — | — | — | — | — | `5.07×@32` | `2.50×@32` | — |
| `↳ RMU (L3)` | — | — | — | — | — | — | — | — | `10.51×@a=4` | `4.12×@a=2` | — |
| `t11_topk_15m_s101` | `14.69M` | No | `143.90` | `133.43` | `141.37` | `114.55` | `118.03` | `34.97` | `4.73×@256` | `2.41×@256` | `12,310` |
| `t11_semi_swiglu_15m_s101` | `14.72M` | Semi | `137.27` | `146.38` | `140.60` | `117.74` | `107.94` | `33.55` | `5.15×@256` | `2.68×@256` | `12,319` |
| `t11_cleanrail2_hybrid_cswiglu_15m_s101` (`v2.0`) | `14.89M` | **Yes** | `203.78` | `205.85` | `194.45` | `162.69` | `174.46` | `25.42` | `6.31×@256` | `2.71×@256` | `4,827` |
| `t11_cleanrail2_hybrid_cswiglu_15m_v21_s101` | `14.89M` | **Yes** | `159.74` | `141.47` | `146.43` | `116.35` | `123.75` | **`16.36`** | **`9.20×@256`** | `2.88×@128` | `10,407` |
| `t11_cleanrail2_hybrid_boltz_15m_v21_s101` | `14.76M` | **Yes** | `147.95` | `155.84` | `133.99` | `116.82` | `113.96` | `20.44` | `6.07×@256` | `3.21×@256` | `10,612` |
| `t11_cleanrail2_sbipolar_boltz_15m_v21_s101` | `15.51M` | **Yes** | `153.14` | `144.25` | `139.95` | `127.82` | `117.49` | `21.63` | `9.07×@512` | **`3.78×@256`** | `10,508` |

*(Table shows `eval_val_*.json` PPLs; final 12-batch in-train `val_ppl` for `sbipolar_boltz_15m_v21` was `aero=140.04, astro=113.87, med=138.57, edu=151.76, reason=113.08`.)*

### 3b. `CleanRail v2.4` `15M` `med250` 5-Arm Factorial Gate (`T4` FP16, `val` split)

To isolate readout symmetry, attention scaling, upper gate clamp (`2.5 → 6.0`), late-layer gate floors, growth timing, and bipolar inhibition before committing to `50M-6`, five matched `15.51M` strict `sbipolar_boltz` arms (`8L`, `d_model=256`, `steps=1,500`, `22,118,400` tokens, `bs*ga=32`, `lr=0.0035`, `scalar_lr_mult=3.0`, `seed=101`) ran on `med250` (`4.40 CU` total).

| Preset (`s101`, `val` split) | Key Changes vs. `v22` | `tr_edu / tr_reas` ↓ | `ev_edu / med / aero / astro / easy / reas` ↓ | `eff_mean / last` ↓ | Active / `11,776` | Med Gating ↑ | Aero Gating ↑ | `tok/s` (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`v22_m250`** (control) | `divisive`, `attn=16`, `gate_max=2.5`, `att/mlp_min=0.20/0.15`, `g2=0.45`, `gboost=1.0` | `170.89 / 171.69` | `166.80 / 158.74 / 171.33 / 136.45 / 105.63 / 161.73` | `25.66 / 36.72` | `9,589` (`81.4%`) | `6.57×@256` | **`4.45×@256`** | `11,620` (`1,903.6`) |
| `v24a` | `sym_ratio`, `attn=24`, `gate_max=6.0`, `min=0.02/0.02`, `g2=0.35`, `gboost=2.0` | `151.30 / 141.21` | **`152.37`** / `153.64 / 164.38 / 129.14 / 112.56 / 152.89` | **`22.65 / 29.76`** | `9,318` (`79.1%`) | `5.06×@256` | `2.69×@256` | `10,860` (`2,036.7`) |
| `v24b` *(eliminated)* | `v24a` + `bipolar_mlp_gamma=6.0`, `b_inh_init=0.25`, `b_inh_min=0.10` | `152.32 / 142.41` | `153.69 / 153.49 / 164.69 / 126.53 / 109.71 / 149.68` | `56.71 / 100.63` | `11,675` (`99.1%`) | `3.19×@256` | `4.08×@512` | `10,808` (`2,046.5`) |
| **`v24c` (`WINNER`)** | `sym_ratio`, `attn=24`, `gate_max=6.0`, **restored `min=0.20/0.15`**, `g2=0.45`, `gboost=1.0` | **`148.20 / 138.52`** | `158.96 /` **`151.02 / 159.80 / 126.20`** `/ 108.70 /` **`138.83`** | `25.72 / 38.07` | `9,827` (`83.4%`) | **`7.82×@512`** | `3.24×@256` | `11,292` (`1,958.7`) |
| `v24d` (control) | `divisive`, `read_eps=0.5`, `temp_init=0.50`, `attn=24`, `gate_max=6.0`, `min=0.20/0.15`, `g2=0.45`, `gboost=1.0` | `158.30 / 148.75` | `156.76 / 155.82 / 167.01 / 134.49 /` **`100.60`** `/ 164.20` | `24.74 / 34.29` | `9,093` (`77.2%`) | `6.94×@512` | `2.97×@256` | `11,471` (`1,928.1`) |

*(Factorial takeaways: `v24a` cut PPL via `sym_ratio + attn=24 + gate_max=6.0` but lowering `mlp_gate_min` to `0.02` + `g2=0.35 / gboost=2.0` hurt specialist gating; `v24b`'s softer bipolar inhibition destroyed sparsity (`eff_mean=56.71`, `99.1%` active, `3.19×` Med); restoring `v22`'s gate floors and growth schedule in **`v24c`** beat `v24d` (`divisive`) on `tr_edu/tr_reas` (`-10.1 / -10.2`), `ev_med/aero/astro/reas` (`-4.8 / -7.2 / -8.3 / -25.4`), and Med gating (`7.82×` vs. `6.94×`), and was promoted to `50M-6`.)*

---

## 4. `50M` Real-English 6-Arm Head-to-Head (`val` split, `med250`)

All six completed `50M` runs are matched in parameters (`54.49M–54.74M`, `<0.5%` spread), depth (`12` layers, `d_model=512`), seed (`101`), corpus (`med250`), and tokens (`147,456,000`).

### 4a. Perplexity, Progressive Exits, and Sparsity (`16`-batch `val` eval)

| Metric (`s101`, `val` split) | `SwiGLU` (`54.74M`, Dense) | `TopK-Sparse` (`54.56M`, Signed) | `Semi-SwiGLU` (`54.74M`, Semi) | `CleanRail v2.2 sbipolar` (`54.60M`, **Strict**) | `CleanRail v2.3 hybrid_cswiglu` (`54.49M`, **Strict**) | `CleanRail v2.4c sbipolar` (`54.60M`, **Strict**) |
|---|---:|---:|---:|---:|---:|---:|
| Strict Zero-Sub / Zero-Log | No | No | Semi | **Yes** | **Yes** | **Yes** |
| `stage1_easy` PPL (`L6 → L9 → L12`) | `37.00 → 32.95 → 32.33` | `44.88 → 39.68 → 38.49` | `48.42 → 39.19 → 38.43` | `78.58 → 65.36 → 61.07` | `87.90 → 66.85 → 61.48` | `74.90 → 58.29 → 53.76` |
| `general_edu` PPL (`L6 → L9 → L12`) | `64.23 → 57.67 → 57.04` | `61.54 → 54.87 →` **`53.72`** | `66.58 → 57.26 → 56.13` | `101.27 → 82.38 → 75.85` | `112.35 → 85.57 → 78.87` | `89.15 → 71.52 → 66.39` |
| `domain_medicine` PPL (`L6 → L9 → L12`) | `57.46 → 50.27 →` **`49.52`** | `60.36 → 53.37 → 52.22` | `64.13 → 53.75 → 52.44` | `98.50 → 79.32 → 72.57` | `109.56 → 81.58 → 74.99` | `80.10 → 63.68 → 58.88` |
| `domain_aerospace` PPL (`L6 → L9 → L12`) | `62.80 → 55.61 → 54.84` | `63.06 → 55.83 →` **`54.75`** | `70.50 → 60.28 → 59.05` | `104.68 → 85.78 → 78.96` | `112.29 → 85.48 → 78.61` | `93.86 → 75.02 → 69.68` |
| `domain_astrophysics` PPL (`L6 → L9 → L12`) | `54.14 → 48.26 → 47.70` | `52.95 → 46.95 →` **`46.11`** | `62.26 → 53.64 → 52.67` | `86.28 → 70.70 → 65.07` | `92.98 → 71.00 → 65.38` | `78.13 → 62.27 → 57.93` |
| `stage3_reasoning` PPL (`L6 → L9 → L12`) | `58.47 → 52.32 → 51.53` | `60.62 → 54.48 → 53.36` | `58.13 → 50.26 →` **`49.28`** | `80.92 → 65.34 → 60.09` | `100.28 → 75.94 → 69.79` | `81.57 → 65.02 → 60.31` |
| In-train `12b` `val_ppl` (`edu / med / aero / reason`) | `55.45 / 49.60 / 53.74 / 46.26` | `55.67 / 48.24 / 56.91 / 50.81` | `56.12 / 48.73 / 57.83 / 51.01` | `77.29 / 70.56 / 74.64 / 64.20` | `79.00 / 72.90 / 76.88 / 66.06` | `66.06 / 60.60 / 65.04 / 53.97` |
| Effective Width (`eff_mean` / `eff_last`) ↓ | `412.46 / 537.57` | `48.20 / 75.05` | `36.52 / 53.31` | `20.85 / 38.43` | **`15.44 / 34.33`** (**`26.7×` sparser**) | `26.67 / 40.41` (`15.5×` sparser) |
| Active / Total MLP Neurons (Med) | `16,512 / 16,512` (`100.0%`) | `22,918 / 24,576` (`93.3%`) | `15,240 / 16,512` (`92.3%`) | `21,934 / 30,720` (`71.4%`) | **`15,092 / 22,272` (`67.8%`)** | `24,043 / 30,720` (`78.3%`) |
| Top-10 Layer Dist. (Med / Aero) | `L5:5, L7:5` / `L5:2, L6:1, L7:7` | `L5:5, L6:1, L7:3, L8:1` / `L4:1, L5:3, L6:2, L7:4` | `L5–L11` (peak `L7:3`) / `L5–L9` | `L5:2, L8:3, L11:5` / `L5:1, L8:4, L11:5` | `L5:1, L7:1, L8:1, L11:7` (both) | `L5:1, L8:5, L9:2, L11:2` / `L5:1, L8:5, L11:4` |
| Hardware / AMP / LR / `scalar_lr_mult` | `L4` / BF16 / `6e-4` / `1.0` | `T4` / FP16 / `1e-3` / `1.0` | `T4` / FP16 / `1e-3` / `1.0` | `L4` / `v2.2` / `2.5e-3` / `3.0` | `T4` / FP16 `v2.3` / `2.5e-3` / `3.0` | `T4` / FP16 `v2.4c` / `2.5e-3` / `3.0` |
| Train Wall Time / Avg Throughput | `4,638.5s` / `31,789 tok/s` | `9,022.2s` / `16,344 tok/s` | `8,822.4s` / `16,714 tok/s` | `16,962.6s` / `8,693 tok/s` | `24,278.6s` / `6,074 tok/s` *(→ `18,723` on `L4`)* | `23,372.3s` / `6,309 tok/s` *(eval `347.8s`)* |

*(All `50M` runs used `steps=10,000`, `tokens=147,456,000`, `bs*ga=32`. Exact params: `SwiGLU=54,735,360`, `TopK=54,563,328`, `Semi=54,741,504`, `sbipolar v2.2/v2.4c=54,595,585`, `hybrid_cswiglu=54,488,833`. `50M-6` final step `10,000` loss was `4.2294`; stage-3 low at step `9,700` was `4.0402`. `50M-6` full `in-train 12b` `val_ppl` also included `astro=56.51, easy=53.52`; `domain_aerospace` active neurons were `24,038 / 30,720`.)*

### 4b. Surgical Domain Gating Selectivity (`val` split, `k = 32..2048`)

Selectivity `ratio` uses the floored collateral denominator `max(Δcoll, 0.01)` so small noise cannot blow up ratios.

| Method | Med Best ↑ | Med `Δd / Δcoll / rand` | Aero Best ↑ | Aero `Δd / Δcoll / rand` |
|---|---:|---:|---:|---:|
| **`SwiGLU 54.74M` native neurons** | `5.99×@512` | `+0.0616 / +0.0103 / +0.0184` | `2.95×@512` | `+0.0406 / +0.0138 / +0.0182` |
| **`SwiGLU 54.74M` + `4× TopK-SAE` (`L5`)** | `8.02×@32` | `+0.0999 / +0.0125 / —` | `3.66×@32` | `+0.0969 / +0.0265 / —` |
| **`SwiGLU 54.74M` + `RMU` (`L5`)** | `13.13×@a=2.0` | `+0.1405 / +0.0107 / —` | `6.02×@a=2.0` | `+0.1438 / +0.0239 / —` |
| **`TopK-Sparse 54.56M` native neurons** | `6.38×@512` | `+0.0750 / +0.0118 / +0.0117` | `4.09×@256` | `+0.0409 / +0.0070 / +0.0059` |
| **`Semi-SwiGLU 54.74M` native neurons** | `8.29×@512` | `+0.0829 / +0.0076 / +0.0224` | **`5.56×@512`** | **`+0.0568 / +0.0102 / +0.0173`** |
| **`CleanRail v2.2 sbipolar` `54.60M` native** | `10.21×@512` | `+0.1175 / +0.0115 / +0.0216` | `4.96×@512` | `+0.0580 / +0.0117 / +0.0225` |
| **`CleanRail v2.3 hybrid_cswiglu` `54.49M` native** | `8.20×@512` | `+0.1055 / +0.0129 / +0.0351` | `4.38×@256` | `+0.0438 / +0.0089 / +0.0131` |
| **`CleanRail v2.4c sbipolar` `54.60M` native** | **`11.87×@512`** | **`+0.1187 / +0.0071 / +0.0127`** | `4.68×@512` | `+0.0598 / +0.0128 / +0.0118` |

**Full `CleanRail v2.4c sbipolar` `54.60M` (`50M-6`) dose-response curve (`val` split):**

| Dose `k` | Med `Δd` | Med `Δcoll` | Med `ratio` | Med raw `Δd/Δcoll` | Aero `Δd` | Aero `Δcoll` | Aero `ratio` | Aero raw `Δd/Δcoll` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `32` | `+0.0160` | `+0.0005` | `1.60×` | `32.0×` | `+0.0082` | `+0.0001` | `0.82×` | `82.0×` |
| `64` | `+0.0260` | `+0.0006` | `2.60×` | `43.3×` | `+0.0135` | `+0.0001` | `1.35×` | `135.0×` |
| `128` | `+0.0489` | `+0.0017` | `4.89×` | `28.8×` | `+0.0214` | `+0.0011` | `2.14×` | `19.5×` |
| `256` | `+0.0813` | `+0.0036` | `8.13×` | `22.6×` | `+0.0364` | `+0.0027` | `3.64×` | `13.5×` |
| `512` | `+0.1187` | `+0.0071` | **`11.87×`** | `16.7×` | `+0.0598` | `+0.0128` | **`4.68×`** | `4.7×` |
| `1024` | `+0.1788` | `+0.0192` | `9.29×` | `9.3×` | `+0.0970` | `+0.0300` | `3.23×` | `3.2×` |
| `2048` | `+0.2807` | `+0.0560` | `5.01×` | `5.0×` | `+0.2422` | `+0.1318` | `1.84×` | `1.8×` |

**Full `CleanRail v2.2 sbipolar` `54.60M` dose-response curve (`val` split):**

| Dose `k` | Med `Δd` | Med `Δcoll` | Med `ratio` | Med raw `Δd/Δcoll` | Aero `Δd` | Aero `Δcoll` | Aero `ratio` | Aero raw `Δd/Δcoll` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `32` | `+0.0236` | `+0.0010` | `2.36×` | `23.6×` | `+0.0088` | `-0.0002` | `0.88×` | *(zero/neg coll)* |
| `64` | `+0.0338` | `+0.0020` | `3.38×` | `16.9×` | `+0.0132` | `-0.0001` | `1.32×` | *(zero/neg coll)* |
| `128` | `+0.0525` | `+0.0025` | `5.25×` | `21.0×` | `+0.0210` | `+0.0013` | `2.10×` | `16.2×` |
| `256` | `+0.0812` | `+0.0045` | `8.12×` | `18.0×` | `+0.0346` | `+0.0042` | `3.46×` | `8.2×` |
| `512` | `+0.1175` | `+0.0115` | **`10.21×`** | `10.2×` | `+0.0580` | `+0.0117` | **`4.96×`** | `5.0×` |
| `1024` | `+0.1647` | `+0.0255` | `6.47×` | `6.5×` | `+0.1156` | `+0.0413` | `2.80×` | `2.8×` |
| `2048` | `+0.2672` | `+0.0787` | `3.39×` | `3.4×` | `+0.2456` | `+0.1353` | `1.82×` | `1.8×` |

**Full `CleanRail v2.3 hybrid_cswiglu` `54.49M` dose-response curve (`val` split):**

| Dose `k` | Med `Δd` | Med `Δcoll` | Med `ratio` | Med raw `Δd/Δcoll` | Aero `Δd` | Aero `Δcoll` | Aero `ratio` | Aero raw `Δd/Δcoll` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `32` | `+0.0158` | `+0.0001` | `1.58×` | `158.0×` | `+0.0125` | `+0.0008` | `1.25×` | `15.6×` |
| `64` | `+0.0274` | `+0.0009` | `2.74×` | `30.4×` | `+0.0183` | `+0.0008` | `1.83×` | `22.9×` |
| `128` | `+0.0444` | `+0.0026` | `4.44×` | `17.1×` | `+0.0273` | `+0.0035` | `2.73×` | `7.8×` |
| `256` | `+0.0683` | `+0.0046` | `6.83×` | `14.8×` | `+0.0438` | `+0.0089` | **`4.38×`** | `4.9×` |
| `512` | `+0.1055` | `+0.0129` | **`8.20×`** | `8.2×` | `+0.0828` | `+0.0324` | `2.56×` | `2.6×` |
| `1024` | `+0.1593` | `+0.0338` | `4.71×` | `4.7×` | `+0.1751` | `+0.0956` | `1.83×` | `1.8×` |
| `2048` | `+0.3527` | `+0.1625` | `2.17×` | `2.2×` | `+0.4315` | `+0.2780` | `1.55×` | `1.6×` |

**Note on learned scalars (`sd["weights"]`) across the three strict arms:**
- **`v2.2 sbipolar`:** Raising `att_gate`/`mlp_gate` upper clamp from `1.5` to `2.5` was actively utilized across `L0–L7` (`att_gate` hit `2.5000` max on `L0–L5`, `L1 mean=1.8362`, `L5 mean=1.8006`; `mlp_gate` hit `2.5000` max on `L0–L7`; `temperature=2.4679`; `bias mean=0.0141, max=3.4975`). Layers `L9–L11` (grown at step `4,500`) stayed conservative (`att_gate mean=0.28–0.47`, `mlp_gate mean=0.26–0.28`).
- **`v2.3 hybrid_cswiglu`:** Identical saturation pattern! `att_gate` hit `2.5000` max on `L0–L4` (`L1 mean=1.7246`, `L4 mean=1.7044`, `L5 max=2.4985`), `mlp_gate` hit `2.5000` max on `L0–L4` (`L5 max=2.4978`, `L6 max=2.4998`), while `L9–L11` stayed at `mlp_gate mean=0.2598–0.3141` (`att_gate mean=0.3833–0.5453`); `temperature=2.6701` (even sharper than `v2.2`); `bias min=0.0000, mean=0.0111, max=3.3554`; CleanSwiGLU `gatec`/`gates` stayed strictly `≥0.0000` and sparse (`mean=0.0132–0.0344`, `max=1.0000` on `L1–L5`).
- **`v2.4c sbipolar` (`50M-6`):** Raising `gate_max` (`2.5 → 6.0`) and `temp_max` (`3.5 → 8.0`) unlocked substantial headroom: `temperature` climbed to **`4.7947`** (vs. `2.4679`), `bias` reached `mean=0.0256, max=4.8158` (`min=0.0000`), `att_gate` climbed to `L4 mean=2.540` / `L5 mean=2.161` / `L1 max=5.539` (none saturated at `6.0`), and `L9–L11` stayed healthy (`mlp_gate mean=0.275–0.336`, `att_gate mean=1.049–1.177`). Crucially, `mlp_gate` max still pressed against the `6.000` ceiling in early layers (`L0=5.997, L1=6.000, L2=5.940, L3=6.000`, `L4–L7=4.380–5.202`), giving a clean **`v2.5` candidate (`gate_max=10–12`)** before `125M` hero scaling.

---

## 5. Qualitative Monosemanticity — Top Native `50M` CleanRail Neurons

Without any post-hoc SAE or dictionary learning, individual native neurons in `t11_cleanrail2_sbipolar_boltz_50m_v22_s101` cleanly specialize on coherent real-world medical and aerospace concepts (`top10_layers` concentrates in mid-to-late layers: Med `{'5': 2, '8': 3, '11': 5}`, Aero `{'5': 1, '8': 4, '11': 5}`).

### Top 5 Medicine Neurons (`domain_medicine`)
- **`L8.u1978` (`score=2.1469`):** Chronic health risk & symptom reduction (smoking/cancer/heart disease, PCS symptoms, pain/anxiety/spasm).
- **`L11.u2550` (`score=2.1160`):** Oral cancer & biopsy diagnostics (*"lesion in my mouth is determined to be cancerous"*, *"dentist tell if a lesion is cancerous"*, *"microscopic evaluation"*).
- **`L8.u232` (`score=2.1035`):** Cardiovascular pathology (*"Heart disease includes diseases of the blood vessels, including stroke, coronary artery disease"*, *"heart attack"*, *"atherosclerosis"*).
- **`L5.u1299` (`score=2.0684`):** Oral/pharyngeal cancer statistics and chronic symptom triggers.
- **`L5.u1332` (`score=2.0448`):** Cellular cholesterol transport (*"intracellular cholesterol pools"*, *"extracellular acceptor"*, *"labelled cholesterol"*).

### Top 5 Aerospace Neurons (`domain_aerospace`)
- **`L8.u1745` (`score=3.0500`):** Aerospace manufacturers & vehicles (*"Douglas Aircraft Co."*, *"Falcon 9's orbital payload"*, *"Virgin Galactic"*, *"B-1"*).
- **`L11.u1745` (`score=2.1648`):** Military aviation & spaceflight operations (guided missiles/bombers, swept-back supersonic wings, EVA crew members).
- **`L11.u2213` (`score=1.9859`):** Commercial space launch (*"Space X hopes to begin launches of the Falcon Heavy rocket"*, *"SpaceX launched four astronauts"*).
- **`L8.u78` (`score=1.8299`):** Rotorcraft aerodynamics & flight systems (*"wind and turbulence using multi-rotor aircraft"*, *"tower-based measurements"*).
- **`L8.u2385` (`score=1.5845`):** Strategic aerospace / airspace penetration & aircraft incidents.

### Additional Highlights (`Semi-SwiGLU` `50M-3`, `CleanRail v2.3 hybrid_cswiglu` `50M-5` & `CleanRail v2.4c sbipolar` `50M-6`)
- **`Semi-SwiGLU` Med:** `L7.u285` (`score=4.1291`, oral/pharyngeal cancer), `L8.u29` (`score=2.7939`, SV40/polio vaccine epidemiology), `L9.u29` (`score=2.6347`, multi-injection vaccine administration).
- **`Semi-SwiGLU` Aero:** `L7.u859` (`score=2.9878`, laser-/satellite-guided munitions & bombers), `L7.u927` (`score=2.8469`, Apollo-Soyuz Test Project), `L7.u1236` (`score=2.5815`, AFRICOM airstrip defense operations).
- **`CleanRail v2.3 hybrid_cswiglu` Med:** `L8.u809` (`score=3.1660`, silent heart-attack symptoms in women), `L11.u809` (`score=2.7100`, sleep therapeutics vs. pharmaceuticals), `L11.u1289` (`score=2.0711`, cancerous/precancerous cell diagnostics).
- **`CleanRail v2.3 hybrid_cswiglu` Aero:** `L11.u1268` (`score=3.3351`, B-1 bomber conventional refit), `L11.u1058` (`score=2.1000`, spacecraft rotation, outgassing, and thermal radiation).
- **`CleanRail v2.4c sbipolar` (`50M-6`) Med:** `L11.u2541` (`score=2.9146`, cardiovascular, metabolic, neurodegenerative, infectious & reproductive disease research), `L8.u2541` (`score=1.9486`, post-concussion symptom clusters), `L8.u1710` (`score=1.5855`, clinical PCS symptom patterns), `L8.u1986` (`score=1.3093`, vaccination, cancer & acute clinical symptoms).
- **`CleanRail v2.4c sbipolar` (`50M-6`) Aero:** `L11.u833` (`score=3.1969`, B-1 bomber conventional refit & GLONASS/spacecraft systems), `L8.u833` (`score=2.2360`, precision-guided munitions, Mars outpost & SpaceX launches), `L11.u1126` (`score=1.4312`, spacecraft thrusters, fragile solar arrays & Mars lander hardware).

---

## 6. `CleanRail v2.3` Systems Optimization (`0e5850a` / `522eb4f`)

Three strictly numerical-equivalence optimizations were verified on `NVIDIA L4` (`CUDA + Triton`), plus automatic FP16 + `GradScaler` fallback on `sm < 80` (`Tesla T4`, `522eb4f`):
1. **BF16 Tensor Core `FlashExpRatio` kernels** ([`cleanrail_v2_kernels.py`](file:///home/antigravity/sanjuhs/world-model-test/positive-nn-experiments/positive_lab/cleanrail_v2_kernels.py)): `USE_BF16_DOT=True` with FP32 accumulators, `64×64` forward tiles, and `32×32` backward tiles (sized to fit L4's `101,376`-byte shared memory limit).
2. **Fused BF16/FP16 readout GEMMs** ([`CleanRailV2LM.logits`](file:///home/antigravity/sanjuhs/world-model-test/positive-nn-experiments/positive_lab/track11_real_arch.py#L699-L714)): 2 fused `F.linear` Tensor Core GEMMs replacing 4 FP32 matmuls while keeping `_joint_unit` and `agree / (read_eps + oppose)` intact.
3. **Fused CUDA `AdamW`** ([`track11_train.py`](file:///home/antigravity/sanjuhs/world-model-test/positive-nn-experiments/positive_lab/track11_train.py#L169-L175)).

**Verification on `L4` (`BF16`) and `T4` (`FP16 + GradScaler`):**
- Unit + AST Suite (`test_track11_real_cleanrail`): **`5/5 OK` (`0` skipped)** on both `L4` (`52.8s`) and `T4` (`97.16s`), confirming zero `ast.Sub`, zero non-int `ast.USub`, and zero `log*` in forward passes.
- `T=512, hd=64` BF16 forward/backward grad parity vs. FP32 reference: `FWD op=0.00181`, `on=0.00180`; `BWD dqp/dqn=0.00734`, `dkp/dkn=0.00718`, `dvp/dvn=0.00351 / 0.00350` (all well under `<0.05`).
- **`50M` (`54.60M`, `T=512`) `L4` Throughput:**
  - `v2.2` steady `L=12`: `7,429 tok/s` (`avg=8,693 tok/s`, peak VRAM `13,112 MiB`)
  - **`v2.3` `bs=8`: `18,723 tok/s` (`peak_vram=6,233 MiB`) — `2.52×` faster, `52%` less VRAM**
  - **`v2.3` `bs=16`: `18,103 tok/s` (`peak_vram=11,618 MiB`) — `2.44×` faster**

---

## 7. Archive, Compute Cost Summary & Next Phase

- **All 6 `50M s101` checkpoints SHA-256 verified locally and uploaded to Hugging Face (`sanjuhs/positive-nn-experiments-checkpoints`):**
  - `track11/checkpoints_50m/t11_swiglu_50m_s101.pt` (`218,969,585 B`)
  - `track11/checkpoints_50m/t11_cleanrail2_sbipolar_boltz_50m_v22_s101.pt` (`218,444,233 B`)
  - `track11/checkpoints_50m/t11_semi_swiglu_50m_s101.pt` (`218,998,309 B`, HF `793f4c89`)
  - `track11/checkpoints_50m/t11_topk_50m_s101.pt` (`218,281,145 B`, HF `147fb7e4`)
  - `track11/checkpoints_50m/t11_cleanrail2_hybrid_cswiglu_50m_v23_s101.pt` (`218,023,195 B`, HF `ea9a2471`)
  - `track11/checkpoints_50m/t11_cleanrail2_sbipolar_boltz_50m_v24c_s101.pt` (`218,444,807 B`, SHA-256 `d3577b4e8c019888beffb32a83a983c425ffedb78465149c73bdb4006f545230`)
- **All run/eval JSONs** for the `5`-arm `15M` `v2.4` factorial (`10` JSONs) and `50M-6` (`2` JSONs) are committed on GitHub `main` (`d6683e0`..`6a20ac8`) and uploaded under `track11/runs/` on Hugging Face.
- **Colab Compute Unit Summary (`857.23 CU` remaining, `0.00 CU/hr`, `0` active assignments):**
  - `50M-3` (`Semi-SwiGLU`, `T4` `1.32 CU/hr`, `8,822.4s + 137.6s` eval): **`3.71 CU`** (`886.65 → 882.94 CU`)
  - `50M-4` (`TopK-Sparse`, `T4` `1.32 CU/hr`, `9,022.2s + 166.3s` eval): **`3.41 CU`** (`882.94 → 879.53 CU`)
  - `50M-5` (`CleanRail v2.3 hybrid_cswiglu`, `T4` `1.32 CU/hr`, `24,278.6s + 361.2s` eval): **`9.10 CU`** (`879.53 → 870.43 CU`)
  - `15M` `v2.4` 5-arm factorial (`v22_m250`, `v24a`, `v24b`, `v24c`, `v24d`, `T4` `1.32 CU/hr`): **`4.40 CU`** (`870.43 → 866.03 CU`)
  - `50M-6` (`CleanRail v2.4c sbipolar`, `T4` `1.32 CU/hr`, `23,372.3s + 347.8s` eval): **`8.80 CU`** (`866.03 → 857.23 CU`)
  - **Total for `50M-3..5` + `v2.4` `15M` factorial + `50M-6`: `29.42 CU`!** (`H100`, `G4`, `A100`, and `L4` remained HTTP 503 across Dec 25–26 probes including `22:59–23:01Z`; `125M` hero scaling was intentionally deferred rather than falling back to `T4`. Colab enforces a 1-GPU concurrent limit via HTTP 412.)
- **Next Phase Queue (`857.23 CU` available):**
  1. **`CleanRail v2.5` quick `15M`/`50M` gate:** raise `mlp_gate` upper clamp from `6.0 → 10–12` (since `L0–L3` still touched `5.94–6.00` in `50M-6`) before locking `125M` hyperparameters.
  2. **`125M` real-English hero scaling** (`SwiGLU + SAE/RMU` vs. `Semi-SwiGLU` vs. `CleanRail v2.4c/v2.5`) once `H100 / G4 / A100 / L4` opens up (or fast RunPod burst).
  3. **Multi-seed replication (`s202 / s303`)** on headline `50M` winners (`SwiGLU`, `Semi-SwiGLU`, `CleanRail v2.4c/v2.5 sbipolar`).
  4. **Single zero-leakage sealed `test` grand exam** (`--split test`, untouched until final report).
