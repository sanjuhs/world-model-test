# Experiment Run Status

- **Workspace:** `/Users/sanju/Desktop/coding/Aigen-code-video-and-more/world-model-test`
- **Experiment Suite:** `positive-nn-experiments/`
- **Version Control:** Private GitHub repository — https://github.com/sanjuhs/world-model-test (`isPrivate: true`, branch `main`)
- **Code Review Thread:** Codex (`01a29940-c45a-7461-8704-786626a92e40`, `gpt-6.3-astra`, `effort=max`)

## Compute Policy & Budget (User-Confirmed)
- **Primary provider:** **Google Colab Pro+** via official `colab` CLI (`sanjuhs123@gmail.com`, single L4 runtime default across all experiments & pilots — reuse `posnn-l4` while active, no concurrent jobs, no RunPod, no GPU upgrades without estimating memory/time/CU from measured throughput and reporting any bottleneck first).
- **Backup / fallback provider:** **RunPod** authorized up to a strict **$20 total ceiling (including disk/volume storage)** — **not launched** (0 pods, `$0.00`).
- **Active compute right now:** `0` RunPod pods (`$0.00`), `1` Colab L4 CLI runtime active (`posnn-l4`, `2.73 CU/hr`).

## Current Pipeline State

| Stage | Provider / Tool | Status | Notes |
| :--- | :--- | :--- | :--- |
| Research findings & experiment plan | Local workspace | Done | `FINDINGS_AND_RESEARCH.md`, `EXPERIMENT_PLAN.md`, `pilot_configs.json`, `analyze_trajectories.py` |
| Launcher & teardown clearance | Codex `gpt-6.3-astra` Max (`51166b8`) | **CLEARED** | 0 P0 blockers; `runpod_launch.sh` unchanged since `51166b8` |
| Exp 1 post-space scorer clearance (`801e6c6`) | Codex `gpt-6.3-astra` Max | **CLEARED** | Verified with real Qwen tokenizer across all 3 × 239 cases; no code-review hold |
| Colab notebook uploaded (private) | Chrome Colab Pro+ | **Uploaded (`a4fa361`)** | `https://colab.research.google.com/drive/19Q93CuqFkNj1fwolJ0NnmHyBilCBVG9A` — untouched (no duplicate runtime) |
| Isolated offline regression suite | `tests/test_regression.py` | Passing (11/11) | Zero live working-tree mutation |
| Experiment 1–3 Smoke Run (`--mode smoke`) | Google Colab CLI (`posnn-l4`) | **DONE & VERIFIED OFF-RUNTIME** | Exit `0` in `21m36s` (`1289s`, `~0.98 CU` wall-time cost); SHA-256 `a30af486...` verified (`26` members, all 4 `.pt` ~24.2 MB + `tokenizer.json` + `eval_bundle_snapshot.json`) |
| Full Stage A: Exp 2 (`--mode full --exp 2`) | Google Colab CLI (`posnn-l4`) | **RUNNING (`task-601`)** | `1200` steps × `batch_size=64` (`9.83M` tok/variant, `39.32M` tok total) + live GPU util & peak VRAM telemetry + auto-verified off-runtime snapshot |
| Full Stage B–C: Exp 3 & Exp 1 (`--mode full`) | Google Colab CLI (`posnn-l4`) | **Queued (same VM)** | Runs sequentially after Exp 2 verification; stop `posnn-l4` immediately after final verified archive download, then request Max review before any scale-up |

## Run Telemetry & Checkpoints
- **Provider / Session:** Google Colab Pro+ CLI — session `posnn-l4` (`gpu-l4-s-ut-ass1b0-gernqm2ox6f0`)
- **GPU Type & VRAM:** NVIDIA L4 (`22.03 GB VRAM`, CC `(8, 9)`, `BF16: True`, `torch 2.14.1+cu130`, `transformers 4.57.6`, `datasets 3.6.0`, `tokenizers 0.22.2`)
- **Runtime Start (UTC):** `2026-12-21T19:47:39Z`
- **Compute Units / Burn Rate:** Started `957.30 CU` → `956.01 CU` at `20:19Z` (`1.29 CU` billed over `~31.5 min` at `2.73 CU/hr`; smoke `1289s` wall-time ≈ `0.98 CU`, meter reported `956.47 CU` right after smoke due to brief billing-meter lag before catching up to `956.01 CU`)
- **Measured Smoke Throughput & Efficiency (L4 BF16):**
  - Exp 1 (`25` Tuned Lens steps + 36-layer × 6-tier complete-answer eval + real-3B drone ablation): `1061.95s` (`~0.81 CU`)
  - Exp 2 (`4` variants × `200` steps × `batch 32` × `seq 128` = `3,276,800` train tokens + eval): `96.87s` → **`33,827 tok/s`** incl. eval (**`44.61M tok/CU`**)
  - Exp 3 (`4` variants ablation + 5-seed layer-matched random controls + depth sweeps): `130.17s`
- **Verified Smoke Scientific Diagnostics (`is_fallback=False`, real TinyStories 2.1M, `tok_sha=495d87dd17804058`):**
  - **Exp 1 (`Qwen2.5-3B-Instruct`):** Tuned Lens `35/35` grads verified (`0` overflows, held-out KL `10.893 → 5.063`); real-3B drone ablation @ `1%` gave `Δdrone_nll=+2.905` vs `Δgeneral_nll=+0.736` (`3.95×` specificity); Cognitive Core `mlp_share`: `0.7039` (memorized facts) vs `0.6780` (fact-free logic).
  - **Exp 2 (`200` steps / `0.82M` tok/variant, ~6.33M params matched):**
    - `baseline`: `49.88%` neg constrained weights, Final PPL `52.38`, `final_token_cosine_sim=0.204`, `mlp_firing_rate=23.5%`, `residual_rms=0.22→0.31`, Selectivity `0.629`
    - `semi_nonnegative`: `0.00%` neg **constrained down-projection weights** (other projections unconstrained by design; `models.py` `verify_constraints()`), Final PPL `57.45`, `final_token_cosine_sim=0.214`, `mlp_firing_rate=9.86%`, `residual_rms=0.16→0.13`, Selectivity `0.757`; smoke probe caveat: `13/483` exact matches (predicts `"10"` across all 93 arithmetic prompts at 200 steps — undertrained at 0.82M tokens)
    - `strictly_positive`: `0.00%` neg constrained weights / `0.00%` neg residual acts, Final PPL `202.77` (`0/483` exact matches at 200 steps, loss still descending from step 80), `final_token_cosine_sim=0.550`, `mlp_firing_rate=0.87%`, `residual_rms=1.44→1.50`, Selectivity `0.162`
    - `completely_positive`: `0.00%` neg constrained weights / `0.00%` neg residual acts, CP factors verified (`cp_all_factors_nonneg=True`, `worst_sym_err=0.0`, `worst_min_eig=+2.71e-5`); **observed collapse at 200 steps**: `0/483` exact matches at every exit (`483` empty parsed final answers), PPL `445→450`, `residual_rms` growing `13.1→58.6` across depth, `mlp_firing_rate=91.1%`, `final_token_cosine_sim=0.99971`, Selectivity `0.001` *(working hypothesis: uncalibrated positive residual/operator amplification — mechanism not yet causally isolated; no scale-up before recovery validation and Max review)*
- **Peak VRAM & GPU Util:** *(capturing live in Full Stage A `task-601`)*
- **Checkpoint & Artifact Persistence Path:**
  - Verified Smoke Archive: `positive-nn-experiments/results_colab_smoke_archive/results_colab_smoke.tar.gz` (`86,119,564 B`, SHA-256 `a30af4861b2e53aca97a40ae8f1815f72138b704a46fe6ca6e8f463bbd7f2129`, extracted to `positive-nn-experiments/results_colab_smoke/`)
  - Full Archives (in progress): `positive-nn-experiments/results_colab_full_archive/` + extracted `positive-nn-experiments/results_colab_full/`
- **Local Log Tail Snapshots:** Smoke: `/Users/sanju/.gemini/antigravity/brain/b6b2a8c2-2e24-4e06-b092-3ac41554af72/.system_generated/tasks/task-537.log` | Full Exp 2: `/Users/sanju/.gemini/antigravity/brain/b6b2a8c2-2e24-4e06-b092-3ac41554af72/.system_generated/tasks/task-601.log`
- **Failures / Anomalies:**
  - ISP IPv6 blackhole caused raw `colab` CLI requests to hang on IPv6 `SYN_SENT`; resolved locally via IPv4-first wrapper invoking official `colab_cli.cli.main()`.
  - Transient websocket drop (`RuntimeError: Connection was lost.`) occurred on `task-583` during initial `os.chdir('/content')` handshake before Exp 1 started; verified `posnn-l4` IDLE with 0 stray processes and `3 MiB` VRAM used, killed stale local client `task-583`, and resumed cleanly on the same `posnn-l4` with Full Exp 2 (`task-601`, mirroring output to `/content/posnn/full_exp2.log`).
