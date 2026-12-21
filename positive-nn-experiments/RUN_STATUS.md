# Experiment Run Status

- **Workspace:** `/Users/sanju/Desktop/coding/Aigen-code-video-and-more/world-model-test`
- **Experiment Suite:** `positive-nn-experiments/`
- **Version Control:** Private GitHub repository — https://github.com/sanjuhs/world-model-test (`isPrivate: true`, branch `main`)
- **Code Review Thread:** Codex (`01a29940-c45a-7461-8704-786626a92e40`, `gpt-6.3-astra`, `effort=max`)

## Compute Policy & Budget (User-Confirmed)
- **Primary provider:** **Google Colab Pro+** (signed-in Chrome session, single runtime only).
- **Backup / fallback provider:** **RunPod** authorized up to a strict **$20 total ceiling (including disk/volume storage)** — **not launched** (no concurrent paid providers).
- **Active compute right now:** `0` RunPod pods (`$0.00`), `0` Colab runtimes started yet (`0` compute units spent).

## Current Pipeline State

| Stage | Provider / Tool | Status | Notes |
| :--- | :--- | :--- | :--- |
| Research findings & experiment plan | Local workspace | Done | `FINDINGS_AND_RESEARCH.md`, `EXPERIMENT_PLAN.md`, `pilot_configs.json`, `analyze_trajectories.py` |
| Launcher & teardown clearance | Codex `gpt-6.3-astra` Max (`51166b8`) | **CLEARED** | 0 P0 blockers; `runpod_launch.sh` unchanged since `51166b8` |
| Exp 1 post-space scorer clearance (`801e6c6`) | Codex `gpt-6.3-astra` Max | **CLEARED** | Verified with real Qwen tokenizer across all 3 × 239 cases; no code-review hold |
| Colab notebook uploaded (private) | Chrome Colab Pro+ | **Uploaded (`a4fa361`)** | `https://colab.research.google.com/drive/19Q93CuqFkNj1fwolJ0NnmHyBilCBVG9A` — do not duplicate upload |
| Isolated offline regression suite | `tests/test_regression.py` | Passing (11/11) | Zero live working-tree mutation |
| Experiment 1–3 GPU Run | Chrome Colab Pro+ | **Ready to select L4 GPU & Run All** | Waiting to attach L4 (or A100) GPU and click Run All on the uploaded notebook |

## Run Telemetry & Checkpoints
- **Provider / Notebook URL:** Google Colab Pro+ — `https://colab.research.google.com/drive/19Q93CuqFkNj1fwolJ0NnmHyBilCBVG9A`
- **GPU Type & VRAM:** *(pending runtime attach — target: L4 24GB or A100)*
- **Runtime Start (UTC):** *(pending)*
- **Compute Units / Burn Rate:** *(pending)*
- **First Training / Validation Loss & Metrics:** *(pending)*
- **Checkpoint & Artifact Persistence Path:** Auto-verified `.tar.gz` snapshots (`after_exp1`, `after_exp2_with_checkpoints`, `after_exp3_final`) + Drive mirror if mounted + Chrome Downloads
- **Failures / Anomalies:** *(none)*
