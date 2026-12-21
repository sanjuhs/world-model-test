# Experiment Run Status

- **Workspace:** `/Users/sanju/Desktop/coding/Aigen-code-video-and-more/world-model-test`
- **Experiment Suite:** `positive-nn-experiments/`
- **Version Control:** Private GitHub repository — https://github.com/sanjuhs/world-model-test (`isPrivate: true`, branch `main`)
- **Code Review Thread:** Codex (`01a29940-c45a-7461-8704-786626a92e40`, `gpt-6.3-astra`, `effort=max`)

## Current Pipeline State

| Stage | Provider / Tool | Status | Notes |
| :--- | :--- | :--- | :--- |
| Research findings & experiment plan | Local workspace | Done | `FINDINGS_AND_RESEARCH.md`, `EXPERIMENT_PLAN.md`, `pilot_configs.json` (exact CP counts + Stage 4 `d_ff_baseline=6144`), `analyze_trajectories.py` (adjacent-depth transitions & mid-regressions verified) |
| Codex `gpt-6.3-astra` max reviews (through `43e5064`) | Codex (`01a29940-...`) | Final allowlist & whitespace fixes applied; narrow clearance pending | Enforced strict positive allowlist (`remove pod` exit `0` + exact single line `pod "<POD_ID>" removed` after excluding only known deprecation warnings); restricted single-space conditioning to exact `space_token_id` with conservative approximate lower-bound label while keeping greedy EM exact for double-space/tab |
| Isolated offline regression suite | `tests/test_regression.py` | Passing (11/11 incl. all 5 negative remove cases) | Covers empty, wrong-ID, still-RUNNING, timeout, and failed `remove pod` with stale inventories + double-space/tab boundaries + zero live-tree mutation |
| Private GitHub backup (`world-model-test`) | GitHub (`sanjuhs/world-model-test`) | Synced | Full workspace committed & pushed privately |
| Active Cloud Compute Check | RunPod + Google Colab | **0 active (`$0/hr`)** | `runpodctl` = 0 pods; Colab = 0 runtimes (`0` compute units spent) |
| Experiment 1–3 GPU Run | Pending narrow Max teardown clearance & direct user sign-off | **On hold** | Holding paid launch until (1) narrow `gpt-6.3-astra` Max teardown clearance returns and (2) user confirms directly in this chat |

## Launch Options (Once Cleared & Confirmed)
- **Option A — RunPod (1 command, immutable snapshots + allowlist-verified double-absence teardown):** Reply directly in this chat with `"Launch RunPod L4"` (or `"Launch RunPod A100"`).
- **Option B — Google Colab:** Sign in to your Google account in the open Colab browser pane (`https://colab.research.google.com`) and reply `"Signed in to Colab"`.

## Metrics & Checkpoints
*(Pending narrow Max clearance and directly authorized GPU launch.)*
