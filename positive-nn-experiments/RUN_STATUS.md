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
| Research findings & experiment plan | Local workspace | Done | `FINDINGS_AND_RESEARCH.md`, `EXPERIMENT_PLAN.md`, `pilot_configs.json`, `analyze_trajectories.py` |
| Launcher & teardown clearance | Codex `gpt-6.3-astra` Max (`51166b8`) | **CLEARED** | 0 P0 blockers; `runpod_launch.sh` unchanged since `51166b8` |
| Exp 1 post-space scorer clearance (`801e6c6`) | Codex `gpt-6.3-astra` Max | **CLEARED** | Verified with real Qwen tokenizer across all 3 × 239 chained-whitespace cases; **no further code-review hold** |
| Colab checkpoint & artifact persistence | `build_colab_notebook.py` / `.ipynb` | Done | Automatically creates verified `.tar.gz` snapshots (gzip CRC/EOF + JSON/JSONL check) after Exp 1, right after Exp 2 (including checkpoints, tokenizer & eval snapshot BEFORE Exp 3), and after Exp 3, with auto-mirror to Google Drive if mounted + browser download |
| Isolated offline regression suite | `tests/test_regression.py` | Passing (11/11) | Zero live working-tree mutation |
| Private GitHub backup (`world-model-test`) | GitHub (`sanjuhs/world-model-test`) | Synced | Full workspace committed & pushed privately |
| Experiment 1–3 GPU Run | Google Colab (`https://colab.research.google.com`) | **Checking sign-in status** | Checking open Colab browser session to upload & run immediately if signed in |

## Run Telemetry & Checkpoints (To Populate Upon Launch)
- **Provider / Job ID / Notebook URL:** *(checking Colab session)*
- **GPU Type & VRAM:** *(pending)*
- **Runtime Start (UTC):** *(pending)*
- **Compute Units / Hourly Rate:** *(pending)*
- **First Training / Validation Loss & Metrics:** *(pending)*
- **Checkpoint & Artifact Persistence Path:** *(pending)*
- **Failures / Anomalies:** *(none)*
