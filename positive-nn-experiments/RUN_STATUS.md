# Experiment Run Status

- **Workspace:** `/Users/sanju/Desktop/coding/Aigen-code-video-and-more/world-model-test`
- **Experiment Suite:** `positive-nn-experiments/`
- **Version Control:** Private GitHub repository — https://github.com/sanjuhs/world-model-test (`isPrivate: true`, branch `main`)
- **Code Review Threads:** Initial/pre-run clearance `01a29940-c45a-7461-8704-786626a92e40` | Post-run Max review `01a29a63-18d9-79c3-a12b-b9c9f5d473bf` (turn `01a29a63-18f3-7e60-8eef-d44d6501e56a`, `gpt-6.3-astra`, `effort=max`)

## Compute Policy & Budget (User-Confirmed)
- **Primary provider:** **Google Colab Pro+** via official `colab` CLI (`sanjuhs123@gmail.com`, single L4 runtime default across all experiments & pilots — no concurrent jobs, no RunPod, no GPU upgrades without estimating memory/time/CU from measured throughput and reporting any bottleneck first).
- **Backup / fallback provider:** **RunPod** authorized up to a strict **$20 total ceiling (including disk/volume storage)** — **not launched** (`0` pods, `$0.00`).
- **Active compute right now:** **`0` RunPod pods (`$0.00`), `0` Colab runtimes (`Usage rate: 0.00/hr`, `posnn-l4` terminated cleanly after verified backup)**.

## Current Pipeline State

| Stage | Provider / Tool | Status | Notes |
| :--- | :--- | :--- | :--- |
| Research findings & experiment plan | Local workspace | Done | `FINDINGS_AND_RESEARCH.md`, `EXPERIMENT_PLAN.md`, `pilot_configs.json`, `analyze_trajectories.py` |
| Launcher & teardown clearance | Codex `gpt-6.3-astra` Max (`51166b8`) | **CLEARED** | 0 P0 blockers; `runpod_launch.sh` unchanged since `51166b8` |
| Exp 1 post-space scorer clearance (`801e6c6`) | Codex `gpt-6.3-astra` Max | **CLEARED** | Verified with real Qwen tokenizer across all 3 × 239 cases |
| Colab notebook uploaded (private) | Chrome Colab Pro+ | **Uploaded (`a4fa361`)** | `https://colab.research.google.com/drive/19Q93CuqFkNj1fwolJ0NnmHyBilCBVG9A` — untouched |
| Isolated offline regression suite | `tests/test_regression.py` | Passing (11/11) | Zero live working-tree mutation |
| Smoke Run (`--mode smoke`, Exp 1–3) | Google Colab CLI (`posnn-l4`) | **DONE & VERIFIED OFF-RUNTIME** | Exit `0`, `1288.99s`; SHA-256 `a30af486...` (`86.1 MB`, 26 members, all 4 `.pt`) |
| Full Run (`--mode full`, Exp 1–3) | Google Colab CLI (`posnn-l4`) | **DONE & VERIFIED OFF-RUNTIME** | Exit `0` across all 3 stages (`1770s` compute total); SHA-256 `b0332ad1...` (`76.2 MB`, 28 members, all 4 `.pt`, `tokenizer.json`, `eval_bundle_snapshot.json`, combined `summary_report.md`) |
| Runtime Teardown (`posnn-l4`) | Google Colab CLI | **TERMINATED & CONFIRMED** | `No active sessions`, `Active assignments: 0`, `Usage rate: 0.00/hr` |
| Post-Run Max Review & Stabilization | Codex `gpt-6.3-astra` Max | **ACTIVE (`01a29a63-18d9-79c3-a12b-b9c9f5d473bf`)** | Reviewing full checkpoints, strict/CP attention+MLP collapse, logic copy-vs-reasoning, Exp 3 domain NLL, and L4 stabilization plan before any edits or scale-up |

## Run Telemetry & Checkpoints
- **Provider / Session:** Google Colab Pro+ CLI — session `posnn-l4` (`gpu-l4-s-ut-ass1b0-gernqm2ox6f0`, **TERMINATED**)
- **GPU Hardware:** NVIDIA L4 (`22.03 GB VRAM`, CC `(8, 9)`, `BF16` hardware supported; `torch 2.14.1+cu130`, `transformers 4.57.6`, `datasets 3.6.0`, `tokenizers 0.22.2`)
- **Runtime Window (UTC):** `2026-12-21T19:47:39Z` → `2026-12-21T20:52:29Z` (~64.8 min total across smoke + full + archive transfers)
- **Compute Units / Burn Rate:** Started `957.30 CU` → Ended **`954.42 CU`** (**`2.88 CU` total spent** = `0.30%` of balance; rate `2.73 CU/hr` while active, **`0.00/hr` now**)
- **Actual Precision Audit (Verified in Code):**
  - **Exp 1 (`Qwen2.5-3B-Instruct`):** `torch.bfloat16` backbone + `float32` low-rank Tuned Lens translators (`0` overflows, `80/80` steps).
  - **Exp 2 & Exp 3 (6.33M custom Transformers):** Default **`float32` (FP32, TF32 matmuls allowed on L4)** — `exp2_constrained_matrix.py` does **not** use `torch.amp.autocast(dtype=torch.bfloat16)` yet! Enabling L4 BF16 autocast (after parity validation) is a direct throughput/CU multiplier.
- **Measured Full-Run Throughput, Peak VRAM & GPU Utilization (L4):**
  - **Full Exp 1 (`80` Tuned Lens steps + 36-layer × 6-tier complete-answer eval + real-3B drone ablation):** `1019.28s`, peak alloc `6.948 GB`, peak reserved `8.453 GB` (`8,906 MiB` nvidia-smi), GPU util `55.0%` mean / `93%` peak (`~0.77 CU`).
  - **Full Exp 2 (`4` variants × `1200` steps × `batch 64` × `seq 128` = `39,321,600` train tokens, FP32):** `618.89s` → **`63,536 tok/s`** incl. eval (**`83.78M tok/CU`**), peak alloc `4.534 GB`, peak reserved `4.814 GB` (`5,186 MiB` nvidia-smi), GPU util `89.1%` mean / `99%` peak (`~0.47 CU`).
  - **Full Exp 3 (ablation sweeps + 5-seed random controls + depth gating):** `131.73s`, peak alloc `0.623 GB`, peak reserved `1.066 GB` (`1,326 MiB` nvidia-smi), GPU util `15.5%` mean / `83%` peak (`~0.10 CU`).

## Verified Full-Run Scientific Findings (`is_fallback=False`, `tok_sha=495d87dd17804058`, `bundle_sha=75e2531061b2157c`)
- **Exp 1 (`Qwen/Qwen2.5-3B-Instruct`, 36 layers, BF16):**
  - Tuned Lens (`80/80` steps, `35/35` verified nonzero grads, `0` overflows, `mean_norm=11.4572`): held-out KL dropped **`10.893 → 3.882`**; final-layer `max_kl = 1.04e-7` (zero double-RMSNorm error).
  - Layer emergence order under Tuned Lens: `syntax` emerges first (`20%` L27 → `60%` L31 → `100%` L35), then `alphabets` & `drone_engineering` (`40%` L31 → `80%/100%` L36), `memorized_facts` (`20%` L31 → `80%` L33 → `100%` L36), and `fact_free_logic` (`20%` L33 → `60%` L35–36) & `arithmetic` (`20%` L35–36) last.
  - Real-3B drone ablation @ `1%`: `drone_nll 5.033 → 7.938 (Δ=+2.905)` vs `general_nll 3.311 → 4.048 (Δ=+0.736)` (**`3.94×` specificity**); @ `2%`: `3.21×` (`+2.900` vs `+0.902`).
  - Cognitive Core `mlp_share`: `0.7039` (memorized facts) vs `0.6780` (fact-free logic).
- **Exp 2 (4 Parameter-Matched ~6.33M Models, 1,200 Steps × Batch 64 = 9.83M tok/variant, FP32):**
  - `baseline` (`6.33M`, `49.91%` neg constrained W, `50.65%` neg residual acts): Val PPL `20.22 → 15.82`, `cos=0.1605`, `fire=13.59%`, Selectivity `0.584`, Total EM **`146/483`** (`L1=130→Fin=146`, `adj W→R=30`, `R→W=14`; Facts `97.5%`, Alphabets `18.3%`, Arith `7.5%`, Logic `0/150`).
  - `semi_nonnegative` (`6.33M`, `0.00%` neg **constrained down-projection weights**, `41.15%` neg residual acts): Val PPL **`19.78 → 15.14`** (**beats baseline at every single layer**), `cos=0.1829`, `fire=3.61%` (sparse, all 8 layers alive `90.9%→97.6%` zeros), Selectivity **`0.780`** (monotonic `0.709→0.823`), Total EM **`125/483`** (`L1=116→Fin=125`, `adj W→R=34`, `R→W=25`; Facts `91.7%`, Alphabets `10.8%`, Arith `2.1%`, Logic `0/150`).
  - `strictly_positive` (`6.33M`, `0.00%` neg constrained W & `0.00%` neg residual acts): Val PPL `49.40 → 49.28` (flat after L2), `cos=0.5005`, `fire=0.63%` (**observed `100.0%` dead MLP zeros in L6–L8** and `99.9%` in L2–L5), Selectivity `0.302`, Total EM `4/483` (`L1=2→Fin=4`, Facts `3.3%`, Logic `0/150`).
  - `completely_positive` (`6.34M`, `0.00%` neg constrained W & `0.00%` neg residual acts, CP verified `all_nonneg=True`, `worst_sym_err=0.0`, `worst_min_eig=-5.81e-8`): **escaped smoke collapse** (`cos=0.5015` vs smoke `0.99971`), Val PPL `51.10 → 48.70` (flat after L2), `fire=4.65%`, L1–L6 selectivity `0.579–0.690` (above baseline) followed by **observed `100.0%` dead MLP zeros in L7–L8**, Total EM `4/483` (`L1=8→Fin=4`, `adj R→W=8`, Facts `3.3%`, Logic `0/150`).
- **Exp 3 (6.33M Capability & Depth Gating):**
  - Across all 4 small models, baseline held-out `drone_nll` (`8.72–9.09`) and `control_domains_nll` (`7.99–8.38`) sit near/above `log(4096)=8.32` (versus `general_nll 2.51–3.80`), and both targeted and layer-matched random ablations yielded negative `Δdrone_nll` on `baseline` (`-0.077` vs random `-0.349`), `semi_nonnegative` (`-0.145` vs random `-0.057`), and `strictly_positive` (`-0.001` vs random `-0.095`). At 5% ablation, `semi_nonnegative` had `19.5×` lower general-text collateral NLL increase (`+0.0074` vs baseline `+0.1444`). *(Observational finding only — root cause of high domain NLL not yet causally isolated.)*

## Pilot Go/No-Go Gate Verdict (`pilot_configs.json`) — **NO-GO FOR IMMEDIATE 117M SCALE-UP**
1. **Collapse Gate (`final_token_cosine_sim < 0.90 AND mlp_firing_rate in [0.05, 0.85]`):** `baseline` PASS (`0.1605`, `13.59%`); `semi_nonnegative` **FAILS written 5% floor** (`0.1829`, `3.61%` — all 8 layers active & beat baseline PPL, so threshold calibration vs. dead-layer check must be explicitly decided); `strictly_positive` & `completely_positive` **HARD FAIL** (deep MLPs `100%` dead in L6–L8 / L7–L8, plus Max checkpoint audit found `strictly_positive` attention `W_v` is exact zero in L2–L8 and `completely_positive` attention updates are negligible in L5–L8).
2. **Quality Gate (`<= 1.25×` baseline PPL = `<= 19.78`):** `semi_nonnegative` **PASS (`15.14`, `0.957×`)**; `strictly_positive` (`3.12×`) & `completely_positive` (`3.08×`) **FAIL**.
3. **Early-Exit Gate:** `baseline` (`130→146/483`; `58→64/318` unique, `12` unique `R→W` flips) & `semi_nonnegative` (`116→125/483`; `50→54/318` unique, `16` unique `R→W` flips) **PARTIAL** (all models `0/150` on novel-nonce logic; offline audit found `tier1_alphabets` has `20/120` unique prompts and `tier3_facts` has `55/120` unique prompts, and `in_prompt_pair=0/150` across all 4 variants while `semi_nonnegative` matched `root_m=20/150`, `tag_m=39/150` vs `baseline` `15/150`, `34/150`); `strictly_positive` & `completely_positive` (`8→4/483`; `4→2/318` unique) **FAIL**.
4. **Capability Gating Gate:** Real 3B LLM (Exp 1) **PASS signal** (`3.94×` @ 1%); 6.33M models (Exp 3) **FAIL** (negative targeted/random `Δdrone_nll` alongside `drone_nll > log(V)`).

## Offline Diagnostic & Curriculum Coordination Notes (Zero GPU Cost)
- **Prioritized next phase (staying on single Colab L4 only, no scale-up):** 6.33M CP/strict stabilization (fixing both attention-vanishing and deep dead-ReLU) + copy-vs-reasoning controls (familiar pairs, novel pairs, direct copy, forced-choice log-likelihood, root/tag partial scoring) with `semi_nonnegative` as reference.
- **Curriculum coordination (`curriculum/build.py:91–119`):** `curriculum/build.py` caps QA examples to `<=128` tokens (`<=256` LM) and writes per-row `offset` and `tokens` into `{split}_{stage}.jsonl` while concatenating raw `<u2` tokens into `{split}_{stage}.bin` without padding. Any trainer consuming `corpus_v1` **must** pack QA examples via row `offset` + `tokens` (never fixed-stride slicing across `.bin`) and assert intact prompt+answer supervision.

## Off-Runtime Verified Archives
- **Smoke Archive:** `positive-nn-experiments/results_colab_smoke_archive/results_colab_smoke.tar.gz` (`86,119,564 B`, SHA-256 `a30af4861b2e53aca97a40ae8f1815f72138b704a46fe6ca6e8f463bbd7f2129`, extracted to `positive-nn-experiments/results_colab_smoke/`)
- **Full Final Archive:** `positive-nn-experiments/results_colab_full_archive/results_colab_full_final.tar.gz` (`76,222,457 B`, SHA-256 `b0332ad14b8959ab2f8052d4d05301f4d9cad06779301f861a77f5657d64ce0e`, 28 members + all 4 `.pt` verified, extracted to `positive-nn-experiments/results_colab_full/`)
- **Local Logs:** Smoke: `task-537.log` | Full Exp 2: `task-601.log` | Full Exp 3: `task-610.log` | Full Exp 1: `task-619.log` | Shutdown: `task-635.log`
- **Failures / Anomalies Resolved:**
  - ISP IPv6 blackhole resolved via local IPv4-first wrapper invoking official `colab_cli.cli.main()`.
  - Transient websocket drop on `task-583` before Exp 1 launched was caught, verified idle (`0` stray processes), and recovered cleanly without duplicate runtimes.
  - Post-Exp 1 summary refresh had a wrong helper name (`generate_summary_report` → `write_summary_report`); refreshed cleanly before final archive download and immediate `colab stop`.
