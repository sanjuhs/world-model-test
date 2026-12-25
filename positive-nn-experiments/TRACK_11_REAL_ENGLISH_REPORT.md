# Track 11: Real-English Scaling Report (`CleanRail v2`, `vocab=32,768`, `seq=512`)

> **Status:** Interim Report — **`val` split only (`zero_leakage=False`)**. The `test` split (`4,712,507` tokens across 6 real-English slices) remains **100% sealed** for the final multi-seed grand exam. Runs `50M-1` (`SwiGLU + 4× TopK-SAE + RMU`) and `50M-2` (`CleanRail v2.2 sbipolar_boltz`, 100% strict zero-subtraction / zero-log) are complete and committed; runs `50M-3` (`Semi-SwiGLU`), `50M-4` (`TopK-Sparse`), and `50M-5` (`CleanRail v2.3 hybrid_cswiglu_50m`) are queued pending high-memory Colab GPU availability (`H100 / G4 / A100 / L4`).

---

## 1. Executive Summary

Track 11 moves Positive Neural Networks off synthetic `corpus_v3` templates onto **real, overlapping English prose** (`vocab=32,768`, `seq=512`, FineWeb-Edu + TinyStories + GSM8K + real Medicine, Aerospace, and Astrophysics documents) while keeping **3-stage curriculum learning**, **progressive layer growth (`6 → 9 → 12` at `50M`, `4 → 6 → 8` at `15M`)**, and **LayerSkip (`0.15`)**.

**Headline `50M` Real-English Breakthrough (`val` split, `147.46M` training tokens, `med250` corpus):**

- **100% strict zero-subtraction, zero-log `CleanRail v2.2` (`t11_cleanrail2_sbipolar_boltz_50m_v22_s101`, `54.60M` params) beats BOTH standard `SwiGLU` native neurons AND post-hoc `4× TopK-SAE` on real-English surgical domain gating:**
  - **Medicine (`domain_medicine`):** **`10.21×@512`** (`Δdomain=+0.1175`, `Δcoll=+0.0115`, `rand=+0.0216`) vs. `SwiGLU 54.74M` native **`5.99×@512`** (`+0.0616` / `+0.0103`) and **`4× TopK-SAE` (`L5`) `8.02×@32`** (`+0.0999` / `+0.0125`).
  - **Aerospace (`domain_aerospace`):** **`4.96×@512`** (`Δdomain=+0.0580`, `Δcoll=+0.0117`, `rand=+0.0225`) vs. `SwiGLU 54.74M` native **`2.95×@512`** (`+0.0406` / `+0.0138`) and **`4× TopK-SAE` (`L5`) `3.66×@32`** (`+0.0969` / `+0.0265`).
  - *(For reference, `RMU` representation steering on `SwiGLU` `L5` scored `13.13×@a=2.0` on Medicine and `6.02×@a=2.0` on Aerospace.)*
- **~20× sparser effective MLP width at `50M`:** `CleanRail v2.2` averages **`eff_mean=20.85`** effective active neurons per layer (`eff_last=38.43`, `21,934–21,952 / 30,720` neurons ever active) vs. `SwiGLU`'s **`eff_mean=412.46`** (`eff_last=537.57`, `16,512 / 16,512` active).
- **Real-English language modeling gap is closing rapidly:** `CleanRail v2.2` (`54.60M`) halved its perplexity from `15M` (`edu 151.76 → 75.85`, `astro 113.87 → 65.07`, `med 138.57 → 72.57`, `aero 140.04 → 78.96`, `reason 113.08 → 60.09`), trailing `SwiGLU 54.74M` (`edu=57.04`, `med=49.52`, `aero=54.84`, `reason=51.53`) by `18.8` PPL on `general_edu` and only `8.6` PPL on `stage3_reasoning`.
- **Custom `CleanRail v2.3` BF16 Tensor Core kernels deliver `2.52×` speedup on `L4`:** Verified at `0e5850a` — `5/5` CUDA+Triton unit/AST tests (`0` skipped), `T=512, hd=64` BF16 parity (`fwd rel_err=0.00181`, `bwd<=0.00734`), **`18,723 tok/s`** at `50M` (`bs=8`, vs. `v2.2` `L=12` steady **`7,429 tok/s`**), while cutting peak VRAM from `13.1 GB` down to **`6.2 GB`**.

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

---

## 4. `50M` Real-English Head-to-Head (`val` split, `med250`)

Both completed `50M` runs are matched in parameters (`54.74M` vs. `54.60M`, `0.26%` delta), layers (`12`, `d_model=512`), seed (`101`), corpus (`med250`), and tokens (`147,456,000`).

### 4a. Perplexity, Progressive Exits, and Sparsity (`16`-batch `val` eval)

| Metric (`s101`, `val` split) | `t11_swiglu_50m_s101` (`54.74M`) | `t11_cleanrail2_sbipolar_boltz_50m_v22_s101` (`54.60M`, **Strict Zero-Sub/Log**) |
|---|---:|---:|
| `stage1_easy` PPL (`L6 → L9 → L12`) | `37.00 → 32.95 → 32.33` | `78.58 → 65.36 → 61.07` |
| `general_edu` PPL (`L6 → L9 → L12`) | `64.23 → 57.67 → 57.04` | `101.27 → 82.38 → 75.85` |
| `domain_medicine` PPL (`L6 → L9 → L12`) | `57.46 → 50.27 → 49.52` | `98.50 → 79.32 → 72.57` |
| `domain_aerospace` PPL (`L6 → L9 → L12`) | `62.80 → 55.61 → 54.84` | `104.68 → 85.78 → 78.96` |
| `domain_astrophysics` PPL (`L6 → L9 → L12`) | `54.14 → 48.26 → 47.70` | `86.28 → 70.70 → 65.07` |
| `stage3_reasoning` PPL (`L6 → L9 → L12`) | `58.47 → 52.32 → 51.53` | `80.92 → 65.34 → 60.09` |
| In-train final `12b` `val_ppl` (`edu / med / aero / reason`) | `55.45 / 49.60 / 53.74 / 46.26` | `77.29 / 70.56 / 74.64 / 64.20` |
| Effective Active Width (`eff_mean` / `eff_last`) | `412.46 / 537.57` | **`20.85 / 38.43`** (**`19.8×` sparser**) |
| Active / Total MLP Neurons | `16,512 / 16,512` (`100%`) | `21,934 / 30,720` (`71.4%`, Med) |
| Train Wall Time / Avg Throughput (`L4`, `v2.2`) | `4,638.5s` / `31,789 tok/s` | `16,962.6s` / `8,693 tok/s` *(→ `18,723 tok/s` in `v2.3`)* |

### 4b. Surgical Domain Gating Selectivity (`val` split, `k = 32..2048`)

Selectivity `ratio` uses the floored collateral denominator `max(Δcoll, 0.01)` so small noise cannot blow up ratios.

| Method | Med Best ↑ | Med `Δd / Δcoll / rand` | Aero Best ↑ | Aero `Δd / Δcoll / rand` |
|---|---:|---:|---:|---:|
| **`SwiGLU 54.74M` native neurons** | `5.99×@512` | `+0.0616 / +0.0103 / +0.0184` | `2.95×@512` | `+0.0406 / +0.0138 / +0.0182` |
| **`SwiGLU 54.74M` + `4× TopK-SAE` (`L5`)** | `8.02×@32` | `+0.0999 / +0.0125 / —` | `3.66×@32` | `+0.0969 / +0.0265 / —` |
| **`SwiGLU 54.74M` + `RMU` (`L5`)** | `13.13×@a=2.0` | `+0.1405 / +0.0107 / —` | `6.02×@a=2.0` | `+0.1438 / +0.0239 / —` |
| **`CleanRail v2.2` `54.60M` native neurons** | **`10.21×@512`** | **`+0.1175 / +0.0115 / +0.0216`** | **`4.96×@512`** | **`+0.0580 / +0.0117 / +0.0225`** |

**Full `CleanRail v2.2` `54.60M` dose-response curve (`val` split):**

| Dose `k` | Med `Δd` | Med `Δcoll` | Med `ratio` | Med raw `Δd/Δcoll` | Aero `Δd` | Aero `Δcoll` | Aero `ratio` | Aero raw `Δd/Δcoll` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `32` | `+0.0236` | `+0.0010` | `2.36×` | `23.6×` | `+0.0088` | `-0.0002` | `0.88×` | *(zero/neg coll)* |
| `64` | `+0.0338` | `+0.0020` | `3.38×` | `16.9×` | `+0.0132` | `-0.0001` | `1.32×` | *(zero/neg coll)* |
| `128` | `+0.0525` | `+0.0025` | `5.25×` | `21.0×` | `+0.0210` | `+0.0013` | `2.10×` | `16.2×` |
| `256` | `+0.0812` | `+0.0045` | `8.12×` | `18.0×` | `+0.0346` | `+0.0042` | `3.46×` | `8.2×` |
| `512` | `+0.1175` | `+0.0115` | **`10.21×`** | `10.2×` | `+0.0580` | `+0.0117` | **`4.96×`** | `5.0×` |
| `1024` | `+0.1647` | `+0.0255` | `6.47×` | `6.5×` | `+0.1156` | `+0.0413` | `2.80×` | `2.8×` |
| `2048` | `+0.2672` | `+0.0787` | `3.39×` | `3.4×` | `+0.2456` | `+0.1353` | `1.82×` | `1.8×` |

**Note on `v2.2` learned scalars (`sd["weights"]`):** Raising the `att_gate`/`mlp_gate` upper clamp from `1.5` to `2.5` was actively utilized across `L0–L7` (`att_gate` hit `2.5000` max on `L0–L5`, `L1 mean=1.8362`, `L5 mean=1.8006`; `mlp_gate` hit `2.5000` max on `L0–L7`; `temperature=2.4679`; `bias mean=0.0141, max=3.4975`). Layers `L9–L11` (grown at step `4,500`) stayed conservative (`att_gate mean=0.28–0.47`, `mlp_gate mean=0.26–0.28`), motivating a future `v2.4` check on clamp ceiling / late-growth LR.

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

---

## 6. `CleanRail v2.3` Systems Optimization (`0e5850a`)

Three strictly numerical-equivalence optimizations were verified on `NVIDIA L4` (`CUDA + Triton`):
1. **BF16 Tensor Core `FlashExpRatio` kernels** ([`cleanrail_v2_kernels.py`](file:///home/antigravity/sanjuhs/world-model-test/positive-nn-experiments/positive_lab/cleanrail_v2_kernels.py)): `USE_BF16_DOT=True` with FP32 accumulators, `64×64` forward tiles, and `32×32` backward tiles (sized to fit L4's `101,376`-byte shared memory limit).
2. **Fused BF16 readout GEMMs** ([`CleanRailV2LM.logits`](file:///home/antigravity/sanjuhs/world-model-test/positive-nn-experiments/positive_lab/track11_real_arch.py#L699-L714)): 2 fused `F.linear` Tensor Core GEMMs replacing 4 FP32 matmuls while keeping `_joint_unit` and `agree / (read_eps + oppose)` intact.
3. **Fused CUDA `AdamW`** ([`track11_train.py`](file:///home/antigravity/sanjuhs/world-model-test/positive-nn-experiments/positive_lab/track11_train.py#L169-L175)).

**Verification on `L4`:**
- Unit + AST Suite (`test_track11_real_cleanrail`): **`5/5 OK` (`0` skipped, `52.8s`)**, confirming zero `ast.Sub`, zero non-int `ast.USub`, and zero `log*` in forward passes.
- `T=512, hd=64` BF16 forward/backward grad parity vs. FP32 reference: `FWD op=0.00181`, `on=0.00180`; `BWD dqp/dqn=0.00734`, `dkp/dkn=0.00718`, `dvp/dvn=0.00351 / 0.00350` (all well under `<0.05`).
- **`50M` (`54.60M`, `T=512`) `L4` Throughput:**
  - `v2.2` steady `L=12`: `7,429 tok/s` (`avg=8,693 tok/s`, peak VRAM `13,112 MiB`)
  - **`v2.3` `bs=8`: `18,723 tok/s` (`peak_vram=6,233 MiB`) — `2.52×` faster, `52%` less VRAM**
  - **`v2.3` `bs=16`: `18,103 tok/s` (`peak_vram=11,618 MiB`) — `2.44×` faster**

---

## 7. Next Campaign Queue & Compute Status

- **Colab status (`886.65 CU` remaining, `0.00 CU/hr`, `0` active sessions):** `H100`, `G4`, `A100`, `A100 --high-mem`, and `L4` returned temporary HTTP 503 during Dec 25 probes (`T4` allocates immediately). `med250.tar.gz` (`353 MB`) and both SHA-256 verified `50M` `.pt` checkpoints are cached locally to skip the 57-minute corpus rebuild as soon as a GPU opens up.
- **Queued immediately on next `H100 / G4 / A100 / L4` allocation (`val` split, `bs*ga=32`, `10,000` steps):**
  1. `50M-3`: `t11_semi_swiglu_50m_s101` (`lr=0.001`)
  2. `50M-4`: `t11_topk_50m_s101` (`lr=0.001`)
  3. `50M-5`: `t11_cleanrail2_hybrid_cswiglu_50m_v23_s101` (`lr=0.0025`, `scalar_lr_mult=3.0`)
- **After `50M` 5-arm table completes:**
  - Multi-seed replication (`s202 / s303`) on `50M` winners
  - `125M` real-English hero scaling (`SwiGLU + SAE/RMU` vs. `Semi` vs. `CleanRail v2.3/v2.4`)
  - Single zero-leakage **sealed `test` grand exam** (`--split test`, untouched until final report)
