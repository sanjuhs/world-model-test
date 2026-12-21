# Experiment Run Status

- **Workspace:** `/Users/sanju/Desktop/coding/Aigen-code-video-and-more/world-model-test`
- **Experiment Suite:** `positive-nn-experiments/`
- **Version Control:** Private GitHub repository — https://github.com/sanjuhs/world-model-test (`isPrivate: true`, branch `main`)
- **Code Review Thread:** Codex (`01a29940-c45a-7461-8704-786626a92e40`, `gpt-6.3-astra`, `effort=max`)

## Compute Policy & Budget (User-Confirmed)
- **Primary provider:** **Google Colab** (using user's existing Colab compute units).
- **Backup / fallback provider:** **RunPod** authorized up to a strict **$20 total ceiling (including disk/volume storage)** if needed, **only** if not running Colab concurrently (**never run concurrent paid providers**).
- **Active compute right now:** `0` RunPod pods (`$0.00`), `0` Colab runtimes (`0` compute units spent).

## Current Pipeline State

| Stage | Provider / Tool | Status | Notes |
| :--- | :--- | :--- | :--- |
| Research findings & experiment plan | Local workspace | Done | `FINDINGS_AND_RESEARCH.md`, `EXPERIMENT_PLAN.md`, `pilot_configs.json` (exact CP counts + Stage 4 `d_ff_baseline=6144`), `analyze_trajectories.py` |
| Launcher & teardown clearance | Codex `gpt-6.3-astra` Max (`51166b8`) | **Cleared** | 0 P0 blockers; `runpod_launch.sh` unchanged since `51166b8` |
| Exp 1 post-space scorer fix (`801e6c6`) | Codex `gpt-6.3-astra` Max | **Targeted scorer check running** | Added horizontal-whitespace tokens to `slash_or_horiz_ws_mask` + unit test + rebuilt `.ipynb`; awaiting Max's independent clearance of `801e6c6` |
| Isolated offline regression suite | `tests/test_regression.py` | Passing (11/11) | Zero live working-tree mutation; verified `_build_boundary_token_masks` stub test, allowlist teardown, `57KB` stdin delivery, atomic snapshots, bounded SSH deadline, SIGTERM cleanup |
| Private GitHub backup (`world-model-test`) | GitHub (`sanjuhs/world-model-test`) | Synced | Full workspace committed & pushed privately |
| Experiment 1–3 GPU Run | Google Colab (`https://colab.research.google.com`) | **Awaiting Google sign-in** | Ready to upload `positive_nn_colab_experiments.ipynb`, select L4/A100 GPU, and click Run All once user confirms sign-in |

## Run Telemetry & Checkpoints (To Populate Upon Launch)
- **Provider / Job ID / Notebook URL:** *(pending)*
- **GPU Type & VRAM:** *(pending)*
- **Runtime Start (UTC):** *(pending)*
- **Compute Units / Hourly Rate:** *(pending)*
- **First Training / Validation Loss & Metrics:** *(pending)*
- **Checkpoint & Artifact Persistence Path:** *(pending)*
- **Failures / Anomalies:** *(none)*
