# Experiment Run Status

- **Workspace:** `/Users/sanju/Desktop/coding/Aigen-code-video-and-more/world-model-test`
- **Experiment Suite:** `positive-nn-experiments/`
- **Version Control:** Private GitHub repository — https://github.com/sanjuhs/world-model-test (`isPrivate: true`, branch `main`)
- **Code Review Thread:** Codex (`01a29940-c45a-7461-8704-786626a92e40`, `gpt-6.3-astra`, `effort=max`)

## Compute Policy & Budget (User-Confirmed)
- **Primary provider:** **Google Colab Pro+** via official `colab` CLI (`sanjuhs123@gmail.com`, single runtime only — no second runtime).
- **Backup / fallback provider:** **RunPod** authorized up to a strict **$20 total ceiling (including disk/volume storage)** — **not launched** (no concurrent paid providers).
- **Active compute right now:** `0` RunPod pods (`$0.00`), `1` Colab L4 CLI runtime active (`posnn-l4`, `2.73 CU/hr`).

## Current Pipeline State

| Stage | Provider / Tool | Status | Notes |
| :--- | :--- | :--- | :--- |
| Research findings & experiment plan | Local workspace | Done | `FINDINGS_AND_RESEARCH.md`, `EXPERIMENT_PLAN.md`, `pilot_configs.json`, `analyze_trajectories.py` |
| Launcher & teardown clearance | Codex `gpt-6.3-astra` Max (`51166b8`) | **CLEARED** | 0 P0 blockers; `runpod_launch.sh` unchanged since `51166b8` |
| Exp 1 post-space scorer clearance (`801e6c6`) | Codex `gpt-6.3-astra` Max | **CLEARED** | Verified with real Qwen tokenizer across all 3 × 239 cases; no code-review hold |
| Colab notebook uploaded (private) | Chrome Colab Pro+ | **Uploaded (`a4fa361`)** | `https://colab.research.google.com/drive/19Q93CuqFkNj1fwolJ0NnmHyBilCBVG9A` — untouched (no duplicate runtime) |
| Isolated offline regression suite | `tests/test_regression.py` | Passing (11/11) | Zero live working-tree mutation |
| Experiment 1–3 Smoke Run (`--mode smoke`) | Google Colab CLI (`posnn-l4`) | **RUNNING** | Exp 1 Tuned Lens finished (35/35 grads, 0 overflows, held-out KL `10.893 -> 5.063`); now in `evaluate_lenses_by_tier` |
| Experiment 1–3 Full Run (`--mode full`) | Google Colab CLI (`posnn-l4`) | **Queued (same VM)** | Launches immediately after smoke invariants & archive verification pass |

## Run Telemetry & Checkpoints
- **Provider / Session:** Google Colab Pro+ CLI — session `posnn-l4` (`gpu-l4-s-ut-ass1b0-gernqm2ox6f0`)
- **GPU Type & VRAM:** NVIDIA L4 (`22.03 GB VRAM`, CC `(8, 9)`, `BF16: True`, `torch 2.14.1+cu130`, `transformers 4.57.6`, `datasets 3.6.0`, `tokenizers 0.22.2`)
- **Runtime Start (UTC):** `2026-12-21T19:47:39Z`
- **Compute Units / Burn Rate:** Started at `957.30 CU`, live balance `956.93 CU` at `19:59Z` (`2.73 CU/hr`, `0.37 CU` spent so far)
- **First Training / Validation Loss & Metrics:** Exp 1 smoke Tuned Lens (`25/25` completed steps, `0` overflows, `35/35` verified nonzero translators, `mean_norm=10.7030`): held-out KL `raw=10.893 -> tuned=5.063` (Exp 2 & Exp 3 metrics pending smoke completion)
- **Peak VRAM / Throughput:** *(recorded upon stage completion)*
- **Checkpoint & Artifact Persistence Path:** Local verified downloads + tarballs under `positive-nn-experiments/results_colab_smoke/` and `positive-nn-experiments/results_colab_full/` (verifying all required JSONs, PNGs, JSONLs, all 4 `.pt` checkpoints, `tokenizer.json`, and `eval_bundle_snapshot.json` directly from extracted downloaded archive before calling `colab stop`)
- **Local Log Tail Snapshot:** `/Users/sanju/.gemini/antigravity/brain/b6b2a8c2-2e24-4e06-b092-3ac41554af72/.system_generated/tasks/task-537.log`
- **Failures / Anomalies:** ISP IPv6 blackhole caused raw `colab` CLI requests to hang on IPv6 `SYN_SENT`; resolved locally via IPv4-first wrapper invoking official `colab_cli.cli.main()`.
