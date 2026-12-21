"""Generates a completely self-contained Google Colab notebook (.ipynb) from `experiments/*.py`.

Uploading just `positive_nn_colab_experiments.ipynb` to Google Colab recreates the exact
Codex-reviewed `experiments/` package via `%%writefile` cells and runs Experiments 1, 2, and 3
one by one with inline visualizations and automatic result saving.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parent
EXP_DIR = ROOT / "experiments"
OUT_NB = ROOT / "positive_nn_colab_experiments.ipynb"


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.rstrip("\n").splitlines()],
    }


def build_notebook() -> Path:
    cells: List[dict] = []

    cells.append(
        _md_cell(
            """# Completely Positive Neural Networks, Layer-Wise Understanding & the Cognitive Core

This standalone Google Colab notebook runs **3 sequential, Codex-reviewed experiments**:

1. **Experiment 1 — Real 3B LLM Layer-by-Layer Probing (`Qwen/Qwen2.5-3B-Instruct`)**:
   - Raw **Logit Lens** vs. low-rank **Tuned Lens** (per-layer backward for T4 VRAM safety, no double RMSNorm on the final layer) across all 36 layers on 6 tiers using complete multi-token answer scoring.
   - **Simulated early-exit** multi-token generation across depths (measuring intermediate representation quality without claiming compute savings).
   - Attention vs. MLP share on Memorized Facts vs. Fact-Free Logic (Cognitive Core probe), plus a real-3B drone-engineering neuron ablation probe.
2. **Experiment 2 — 4-Way Parameter-Matched Constrained Transformer Matrix (LayerSkip Multi-Exit)**:
   - Trains 4 parameter-matched 8-layer Transformers head-to-head on identical batch sequences:
     - `baseline` (unconstrained ReLU Transformer)
     - `strictly_positive` ($W \\ge 0$, RMSNorm $\\gamma \\ge 0$, thresholded ReLU $\\text{ReLU}(xW^T - \\tau)$)
     - `semi_nonnegative` (signed attention/detectors + sparse non-negative MLP features & $W_{\\text{down}} \\ge 0$)
     - `completely_positive` (CP-operator-factorized blocks: $M = B B^T, B \\ge 0$ across every layer)
   - Verifies finiteness, `0.0%` negative weights/activations, non-negative CP factors across all layers, representation health (firing rate, cosine similarity, attention entropy), token-weighted exit perplexity, and full-answer exact match.
3. **Experiment 3 — Selective Capability Gating (Positive Circuit Ablation & Depth Gating)**:
   - Measures target-vs-collateral Pareto frontiers on prefix-free held-out domain sentences with **layer-matched random controls** (5 seeds) and depth gating curves.

> **Recommended Colab Runtime:** `Runtime -> Change runtime type -> T4 / L4 / A100 GPU`. (Estimated budget: ~3–15 compute units total.)"""
        )
    )

    cells.append(
        _code_cell(
            """# Cell 1: GPU Check & Pinned Dependencies
import os, torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM, CC={torch.cuda.get_device_capability(0)})")
else:
    print("WARNING: No GPU detected! Switch to GPU via Runtime -> Change runtime type.")

!pip install -q "transformers>=4.46,<5.0" "datasets>=2.20,<4.0" "tokenizers>=0.20,<1.0" "accelerate>=0.34,<2.0" "matplotlib>=3.8,<4.0" """
        )
    )

    cells.append(
        _md_cell(
            """## Setup: Sync Codex-Reviewed `experiments/` Modules

The cells below write the exact reviewed `experiments/` package into the Colab workspace so this notebook is 100% self-contained."""
        )
    )

    cells.append(
        _code_cell(
            """import os
os.makedirs("experiments", exist_ok=True)
os.makedirs("results", exist_ok=True)"""
        )
    )

    module_order = [
        "__init__.py",
        "models.py",
        "datasets.py",
        "exp1_real_llm_layers.py",
        "exp2_constrained_matrix.py",
        "exp3_capability_gating.py",
    ]
    for fname in module_order:
        src = (EXP_DIR / fname).read_text(encoding="utf-8")
        cells.append(_code_cell(f"%%writefile experiments/{fname}\n{src}"))

    cells.append(
        _md_cell(
            """## Quick Configuration (Auto-Tuned for Your Colab GPU)"""
        )
    )

    cells.append(
        _code_cell(
            """import gzip, json, pathlib, shutil, tarfile, time
import torch

VRAM_GB = (
    torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if torch.cuda.is_available()
    else 0.0
)

RUN_ID = time.strftime("colab_%Y%m%d_%H%M%S")
EXP1_MODEL = "Qwen/Qwen2.5-3B-Instruct"
EXP1_TUNED_LENS_STEPS = 80 if VRAM_GB >= 14 else 40

EXP2_STEPS = 1200 if VRAM_GB >= 22 else (700 if VRAM_GB >= 14 else 250)
EXP2_BATCH_SIZE = 64 if VRAM_GB >= 22 else 32

# Optional automatic persistence:
# - Always builds an integrity-checked tar.gz snapshot after Exp 1, Exp 2 (with checkpoints), and Exp 3.
# - If Google Drive is already mounted at /content/drive/MyDrive, automatically mirrors verified snapshots there.
# - Set AUTO_DOWNLOAD_SNAPSHOTS = True to trigger browser downloads right after Exp 2 & Exp 3.
AUTO_DOWNLOAD_SNAPSHOTS = True


def persist_verified_snapshot(stage_label: str, include_checkpoints: bool = True) -> pathlib.Path:
    \"\"\"Pack results/ into a verified gzip/tar archive right after a stage (immune to later runtime loss).\"\"\"
    snap_dir = pathlib.Path("snapshots")
    snap_dir.mkdir(parents=True, exist_ok=True)
    archive = snap_dir / f"{RUN_ID}_{stage_label}.tar.gz"
    tmp_archive = snap_dir / f".{RUN_ID}_{stage_label}.tmp.tar.gz"
    res_root = pathlib.Path("results")

    with tarfile.open(tmp_archive, "w:gz") as tf:
        for p in sorted(res_root.rglob("*")):
            if not p.is_file():
                continue
            if (not include_checkpoints) and ("checkpoints" in p.parts):
                continue
            tf.add(p, arcname=str(p.relative_to(res_root)))

    # Verify full gzip CRC/EOF and tar structure + JSON/JSONL parseability
    with gzip.open(tmp_archive, "rb") as gz:
        while gz.read(65536):
            pass
    with tarfile.open(tmp_archive, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        assert len(members) > 0, f"Empty snapshot archive for {stage_label}"
    for jf in res_root.rglob("*.json"):
        with open(jf, "r", encoding="utf-8") as f:
            json.load(f)
    for jlf in res_root.rglob("*.jsonl"):
        with open(jlf, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    json.loads(ln)

    tmp_archive.replace(archive)
    size_mb = archive.stat().st_size / (1024**2)
    print(f"[persist] Verified snapshot ready: {archive} ({size_mb:.2f} MB)")

    # Mirror to Google Drive automatically if mounted
    drive_root = pathlib.Path("/content/drive/MyDrive")
    if drive_root.exists():
        drive_dest = drive_root / "positive_nn_experiments_results" / RUN_ID
        drive_dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive, drive_dest / archive.name)
        print(f"[persist] Mirrored verified snapshot to Google Drive: {drive_dest / archive.name}")

    if AUTO_DOWNLOAD_SNAPSHOTS and stage_label in ("after_exp2_with_checkpoints", "after_exp3_final"):
        try:
            from google.colab import files as colab_files
            colab_files.download(str(archive))
        except Exception as exc:
            print(f"[persist] Browser download skipped ({exc}); archive remains safely at {archive}")
    return archive


print(f"Configured RUN_ID={RUN_ID} | EXP1_MODEL={EXP1_MODEL}, EXP2_STEPS={EXP2_STEPS}, EXP2_BATCH_SIZE={EXP2_BATCH_SIZE}")"""
        )
    )

    cells.append(
        _md_cell(
            """## Experiment 1 — Real 3B LLM Layer-by-Layer Probing & Cognitive Core Separation"""
        )
    )

    cells.append(
        _code_cell(
            """from IPython.display import Image, display
from experiments.exp1_real_llm_layers import run_experiment_1

exp1_res = run_experiment_1(
    model_name=EXP1_MODEL,
    out_dir="results",
    tuned_lens_steps=EXP1_TUNED_LENS_STEPS,
)

print("\\n=== Simulated Early-Exit Generations (Full Backbone + Tuned Lens, No Compute Speedup Claimed) ===")
for label, gen_map in exp1_res["simulated_early_exit"]["generations"].items():
    print(f"\\n[{label}] Prompt: {gen_map['prompt']}")
    for k, v in gen_map.items():
        if k.startswith("sim_exit_layer_"):
            print(f"  {k:18s}: {v}")

print("\\n=== Real-3B Drone Neuron Ablation Mini-Test ===")
for row in exp1_res["cognitive_core_and_neurons"]["real_llm_drone_gating_sweep"]:
    print(row)

display(Image("results/exp1_layer_emergence.png"))
display(Image("results/exp1_neuron_selectivity.png"))
persist_verified_snapshot("after_exp1", include_checkpoints=False)"""
        )
    )

    cells.append(
        _md_cell(
            """## Experiment 2 — 4-Way Parameter-Matched Constrained Transformer Matrix (LayerSkip Multi-Exit)"""
        )
    )

    cells.append(
        _code_cell(
            """from IPython.display import Image, display
from experiments.exp2_constrained_matrix import run_experiment_2, VARIANTS

exp2_res = run_experiment_2(
    out_dir="results",
    steps=EXP2_STEPS,
    batch_size=EXP2_BATCH_SIZE,
)

print("\\n=== Empirical Constraint & Forward-Health Verification ===")
for v in VARIANTS:
    d = exp2_res["variants"][v]
    ver = d["constraint_verification"]
    print(
        f"{v:20s} | params={d['param_count']/1e6:.2f}M "
        f"| finite={ver['all_weights_finite'] and ver['all_acts_finite']} "
        f"| neg_w={ver['frac_negative_constrained_weights']*100:.2f}% "
        f"| neg_act={ver['frac_negative_residual_acts']*100:.2f}% "
        f"| fire={ver['mlp_firing_rate']*100:.1f}% "
        f"| tok_cos={ver['final_token_cosine_sim']:.2f} "
        f"| final_ppl={d['per_layer_val_ppl'][-1]:.2f}"
    )
    if v == "completely_positive":
        print(
            f"   -> CP Factor Verification (all layers): all_factors_nonneg={ver['cp_all_factors_nonneg']}, "
            f"min_B_mlp={ver['cp_min_mlp_factor']:.2e}, worst_active_sym_err={ver['cp_active_mlp_worst_sym_err']:.2e}, "
            f"worst_active_min_eig={ver['cp_active_mlp_worst_min_eig']:.2e}"
        )

display(Image("results/exp2_training_and_exits.png"))
display(Image("results/exp2_tier_by_layer.png"))
# Persist verified checkpoints, tokenizer, eval snapshot & JSONL trajectories BEFORE Exp 3 runs!
persist_verified_snapshot("after_exp2_with_checkpoints", include_checkpoints=True)"""
        )
    )

    cells.append(
        _md_cell(
            """## Experiment 3 — Selective Capability Gating (Positive Circuit Ablation & Depth Gating)"""
        )
    )

    cells.append(
        _code_cell(
            """from IPython.display import Image, Markdown, display
from experiments.exp3_capability_gating import run_experiment_3

exp3_res = run_experiment_3(out_dir="results")
display(Image("results/exp3_gating_pareto.png"))
display(Markdown(open("results/summary_report.md").read()))
persist_verified_snapshot("after_exp3_final", include_checkpoints=True)"""
        )
    )

    cells.append(
        _md_cell(
            """## Optional: Save All Results & Plots to Google Drive"""
        )
    )

    cells.append(
        _code_cell(
            """# Uncomment to persist results to Google Drive:
# from google.colab import drive
# import shutil
# drive.mount('/content/drive')
# shutil.copytree('results', '/content/drive/MyDrive/positive_nn_experiments_results', dirs_exist_ok=True)
# print("Saved to Google Drive!")"""
        )
    )

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "gpuType": "L4",
            },
        },
        "cells": cells,
    }

    OUT_NB.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    print(f"Built standalone Colab notebook: {OUT_NB} ({len(cells)} cells)")
    return OUT_NB


if __name__ == "__main__":
    build_notebook()
