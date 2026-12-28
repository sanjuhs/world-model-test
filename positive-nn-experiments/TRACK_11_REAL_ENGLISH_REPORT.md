# Track 11: Real-English Scaling Report (`CleanRail v2`, `vocab=32,768`, `seq=512`)

> **Validation only.** All six 50M models and the five 15M v2.4 variants used seed 101. The held-out test split of 4,712,507 tokens is reserved for a future multi-seed evaluation. See the [training and evaluation records](positive_lab/runs/track11/) and [artifact instructions](README.md#track-11).

---

## 1. What the validation results support

**For comparisons across models, start with the [paired review](track11_review/README.md).** The historical experiments below used real English, three curriculum stages, progressive growth and LayerSkip. They provide exploratory evidence about those configurations. They cannot isolate the effect of a particular weight constraint, curriculum or training strategy.

- **Language modeling.** On 128 identical general-education windows, dense SwiGLU and Semi-SwiGLU both score 56.71 perplexity. TopK scores 56.33. The paired intervals for both differences from dense include zero. The earlier claim of a Semi win used separate validation samples without recorded offsets.
- **Activation concentration.** Semi's archived effective width is 36.52 versus 412.46 for dense. This motivates a matched signed control. Despite the historical name, Semi uses ReLU on both gated branches, a nonnegative normalized down projection and a signed tied vocabulary readout.
- **Strict models.** CleanRail v2.4c scores 68.27 on the paired sample, 13.21% lower than v2.2 and 20.39% higher than dense. Several settings changed together. The final checkpoint contains one MLP gate exactly at the ceiling out of 3,072.
- **Domain interventions.** The v2.4c medicine ratio of 11.87× below falls to 2.89× in a smaller matched check. Targeted removal still raises target loss more than random removal across all eight checks. The available evidence leaves the model ranking and downstream effects uncertain.

Sections 2–7 preserve the original corpus counts, runs, validation sweeps and hardware observations. The [archived code](https://github.com/sanjuhs/world-model-test/tree/5d65c72214e63d3ac230866a0afad46b90ea8c58/positive-nn-experiments) reproduces the historical protocol. The current tools implement the [revised protocol](README.md#new-experiments).

## 2. Corpus (`med250`), Tokenizer, and Curriculum Protocol

The [corpus manifest](positive_lab/runs/track11/real_corpus_med250_manifest.json) lists the shards built with `tokenizer_32k.json` (32,768 BPE tokens, `eos_id=2`).

For TinyStories and FineWeb-Edu, the first four bytes of a document's SHA-256 interpreted as a big-endian integer modulo 100 determine the split. Buckets 0–95 go to training, 96–97 to validation and 98–99 to test. Official GSM8K training examples use 96–97 for validation and all other buckets for training. Official tests stay in test. The reasoning slice mixes math prose with worked solutions. Perplexity on this mixture cannot measure answer accuracy.

- **Totals:** `train = 257,578,868` tokens, `val = 4,579,354` tokens, `test = 4,712,507` tokens (`1,000,000` FineWeb-Edu docs scanned; built in `3,419.81s`).

| Slice | Train Tokens | Train Docs | Val Tokens | Sealed Test Tokens |
|---|---:|---:|---:|---:|
| `stage1_easy` (TinyStories) | `40,000,047` | `180,602` | `1,100,110` | `1,100,051` |
| `general_edu` (FineWeb-Edu) | `140,000,293` | `170,156` | `1,100,020` | `1,102,728` |
| `domain_medicine` | `22,003,436` | `14,066` | `1,101,245` | `1,101,565` |
| `domain_aerospace` | `22,000,544` | `10,424` | `488,542` | `536,575` |
| `domain_astrophysics` | `15,571,654` | `9,113` | `314,401` | `216,330` |
| `stage3_reasoning` (math prose and GSM8K) | `18,002,894` | `14,909` | `475,036` | `655,258` |

Each 50M model saw 32 sequences per step at length 256 for the first 2,000 steps and 512 for the remaining 8,000 (147,456,000 tokens total). Training used three curriculum stages with transitions at 20% and 75%, progressive layer growth (`L6 → L9 → L12`) and LayerSkip (`0.15`). The original standalone evaluation used `track11_eval --split val --eval-batches 16 --doses 0,32,64,128,256,512,1024,2048`.

---

## 3. `15M` Pilot (`v2.0`) & `CleanRail v2.1` PPL-Closure Ablation (`val` split)

The pilots in the first table used `steps=2,400`, `35,389,440` tokens (`bs=8, ga=4`), `8` layers (`d_model=256`), and `val` evaluation. `CleanRail v2.1` added `scalar_lr_mult=3.0` and raised LR (`0.0035`) with fused Triton kernels (`2.16×` faster than `v2.0`: `4,827 → 10,407 tok/s`).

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

### 3b. `CleanRail v2.4` `15M` `med250` Five-Preset Comparison (`T4` FP16, `val` split)

Five 15.51M strict sbipolar models used 1,500 steps, 22,118,400 targets and seed 101 on med250. These presets combine changes in readout, attention, gate bounds, growth and inhibition. The design cannot estimate independent effects for each factor.

| Preset (`s101`, `val` split) | Key Changes vs. `v22` | `tr_edu / tr_reas` ↓ | `ev_edu / med / aero / astro / easy / reas` ↓ | `eff_mean / last` ↓ | Active / `11,776` | Med Gating ↑ | Aero Gating ↑ | `tok/s` (`s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`v22_m250`** (control) | `divisive`, `attn=16`, `gate_max=2.5`, `att/mlp_min=0.20/0.15`, `g2=0.45`, `gboost=1.0` | `170.89 / 171.69` | `166.80 / 158.74 / 171.33 / 136.45 / 105.63 / 161.73` | `25.66 / 36.72` | `9,589` (`81.4%`) | `6.57×@256` | **`4.45×@256`** | `11,620` (`1,903.6`) |
| `v24a` | `sym_ratio`, `attn=24`, `gate_max=6.0`, `min=0.02/0.02`, `g2=0.35`, `gboost=2.0` | `151.30 / 141.21` | **`152.37`** / `153.64 / 164.38 / 129.14 / 112.56 / 152.89` | **`22.65 / 29.76`** | `9,318` (`79.1%`) | `5.06×@256` | `2.69×@256` | `10,860` (`2,036.7`) |
| `v24b` *(eliminated)* | `v24a` + `bipolar_mlp_gamma=6.0`, `b_inh_init=0.25`, `b_inh_min=0.10` | `152.32 / 142.41` | `153.69 / 153.49 / 164.69 / 126.53 / 109.71 / 149.68` | `56.71 / 100.63` | `11,675` (`99.1%`) | `3.19×@256` | `4.08×@512` | `10,808` (`2,046.5`) |
| **`v24c` (selected preset)** | `sym_ratio`, `attn=24`, `gate_max=6.0`, **restored `min=0.20/0.15`**, `g2=0.45`, `gboost=1.0` | **`148.20 / 138.52`** | `158.96 /` **`151.02 / 159.80 / 126.20`** `/ 108.70 /` **`138.83`** | `25.72 / 38.07` | `9,827` (`83.4%`) | **`7.82×@512`** | `3.24×@256` | `11,292` (`1,958.7`) |
| `v24d` (control) | `divisive`, `read_eps=0.5`, `temp_init=0.50`, `attn=24`, `gate_max=6.0`, `min=0.20/0.15`, `g2=0.45`, `gboost=1.0` | `158.30 / 148.75` | `156.76 / 155.82 / 167.01 / 134.49 /` **`100.60`** `/ 164.20` | `24.74 / 34.29` | `9,093` (`77.2%`) | `6.94×@512` | `2.97×@256` | `11,471` (`1,928.1`) |

The pilot selected v24c for the larger run. It had lower recorded in-training education and reasoning perplexity than v24d, and higher medicine selectivity. Other comparisons vary by slice. The pilot is an exploratory selection on validation data.

---

## 4. `50M` Real-English 6-Arm Head-to-Head (`val` split, `med250`)

The six models are close in parameter count (54.49M–54.74M) and share depth, seed and token budget. Hardware, precision, learning rates, microbatches and sampled windows varied. Even with the same seed, the old sampler could change data order with the microbatch size. The [sampler simulation](track11_review/sampler.json) quantifies this effect. The following tables show archived measurements. Use [paired validation](track11_review/README.md) for general-education comparisons.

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
| Effective Width (`eff_mean` / `eff_last`) ↓ | `412.46 / 537.57` | `48.20 / 75.05` | `36.52 / 53.31` | `20.85 / 38.43` | **`15.44 / 34.33`** | `26.67 / 40.41` |
| Active / Total MLP Neurons (Med) | `16,512 / 16,512` (`100.0%`) | `22,918 / 24,576` (`93.3%`) | `15,240 / 16,512` (`92.3%`) | `21,934 / 30,720` (`71.4%`) | **`15,092 / 22,272` (`67.8%`)** | `24,043 / 30,720` (`78.3%`) |
| Top-10 Layer Dist. (Med / Aero) | `L5:5, L7:5` / `L5:2, L6:1, L7:7` | `L5:5, L6:1, L7:3, L8:1` / `L4:1, L5:3, L6:2, L7:4` | `L5–L11` (peak `L7:3`) / `L5–L9` | `L5:2, L8:3, L11:5` / `L5:1, L8:4, L11:5` | `L5:1, L7:1, L8:1, L11:7` (both) | `L5:1, L8:5, L9:2, L11:2` / `L5:1, L8:5, L11:4` |
| Hardware / AMP / LR / `scalar_lr_mult` | `L4` / BF16 / `6e-4` / `1.0` | `T4` / FP16 / `1e-3` / `1.0` | `T4` / FP16 / `1e-3` / `1.0` | `L4` / `v2.2` / `2.5e-3` / `3.0` | `T4` / FP16 `v2.3` / `2.5e-3` / `3.0` | `T4` / FP16 `v2.4c` / `2.5e-3` / `3.0` |
| Train Wall Time / Avg Throughput | `4,638.5s` / `31,789 tok/s` | `9,022.2s` / `16,344 tok/s` | `8,822.4s` / `16,714 tok/s` | `16,962.6s` / `8,693 tok/s` | `24,278.6s` / `6,074 tok/s` *(→ `18,723` on `L4`)* | `23,372.3s` / `6,309 tok/s` *(eval `347.8s`)* |

*(All `50M` runs used `steps=10,000`, `tokens=147,456,000`, `bs*ga=32`. Exact params: `SwiGLU=54,735,360`, `TopK=54,563,328`, `Semi=54,741,504`, `sbipolar v2.2/v2.4c=54,595,585`, `hybrid_cswiglu=54,488,833`. `50M-6` final step `10,000` loss was `4.2294`; stage-3 low at step `9,700` was `4.0402`. `50M-6` full `in-train 12b` `val_ppl` also included `astro=56.51, easy=53.52`; `domain_aerospace` active neurons were `24,038 / 30,720`.)*

### 4b. Exploratory domain selectivity (`val` split, `k = 32..2048`)

The [evaluator](positive_lab/track11_eval.py) computes selectivity as `Δdomain / max(abs(Δcoll), 0.01)`. Here `Δcoll` is the mean change in negative log likelihood across the three control slices. The floor limits the effect of near-zero changes. Each reported best dose was selected on validation data. SAE features, native units and steering strengths are different interventions. Their maxima have different costs. Report changes on every individual control before interpreting the ratios.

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

### 4c. Gate saturation

[Direct checkpoint inspection](track11_review/checkpoint_checks.json) counts 7 of 3,072 MLP gates exactly at 2.5 in v2.2 and 17 in v2.3. In v2.4c, 1 of 3,072 equals 6.0, 3 fall within 0.01 and 4 within 1%. A rounded layer maximum obscures how few entries reach the cap. These final snapshots cannot establish sustained clipping during training.

---

## 5. Training passages associated with high activation

The following are qualitative labels for training examples with high activation. Some passages repeat or overlap. A few snippets cannot establish that a unit responds exclusively to one concept. Check diverse unseen sources and counterexamples before assigning a concept label. The first two lists refer to `t11_cleanrail2_sbipolar_boltz_50m_v22_s101`.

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

The original runs reported three optimizations and numerical tolerance checks on `NVIDIA L4` (`CUDA + Triton`), plus automatic FP16 + `GradScaler` fallback on `sm < 80` (`Tesla T4`, `522eb4f`):
1. **BF16 Tensor Core `FlashExpRatio` kernels** ([`cleanrail_v2_kernels.py`](positive_lab/cleanrail_v2_kernels.py)): `USE_BF16_DOT=True` with FP32 accumulators, `64×64` forward tiles, and `32×32` backward tiles (sized to fit L4's `101,376`-byte shared memory limit).
2. **Fused BF16/FP16 readout GEMMs** ([`CleanRailV2LM.logits`](positive_lab/track11_real_arch.py)): 2 fused `F.linear` Tensor Core GEMMs replacing 4 FP32 matmuls while keeping `_joint_unit` and `agree / (read_eps + oppose)` intact.
3. **Fused CUDA `AdamW`** ([`track11_train.py`](positive_lab/track11_train.py)).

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
The [run archive](positive_lab/runs/track11/) includes the 15M presets and 50M evaluations. The historical compute log estimated 29.42 Colab units for 50M runs 3–6 and the five 15M presets combined. This excludes earlier runs and data preparation.

## 8. Next experiment

Use the [replication plan](track11_review/README.md#before-scaling) before increasing model size. Match training examples, include the signed ReLU control and repeat at seeds 101, 202 and 303. Publish target and individual control losses, question-answering accuracy and uncertainty across seeds. Finalize the protocol on validation before using the held-out split.
