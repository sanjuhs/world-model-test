#!/usr/bin/env python3
"""Standalone CLI entrypoint to run Experiments 1, 2, and 3 sequentially on any CUDA GPU
(Google Colab, RunPod L4/A100, or local GPU).

Examples:
    python3 run_all.py --mode smoke --out-dir results_smoke
    python3 run_all.py --mode full --out-dir results_full
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp1_real_llm_layers import run_experiment_1
from experiments.exp2_constrained_matrix import run_experiment_2
from experiments.exp3_capability_gating import run_experiment_3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Positive/CP NN & Layer-Wise Experiments 1-3")
    p.add_argument("--mode", choices=["smoke", "full"], default="full", help="Run budget preset")
    p.add_argument("--exp", default="1,2,3", help="Comma-separated experiments to run (e.g. 1,2,3 or 2,3)")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="HF model for Experiment 1")
    p.add_argument("--out-dir", default="results", help="Output directory for JSON, plots, and checkpoints")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exps = {int(x.strip()) for x in args.exp.split(",") if x.strip()}

    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if cuda_ok
        else 0.0
    )
    cc = torch.cuda.get_device_capability(0) if cuda_ok else (0, 0)

    print("=" * 72)
    print(f"Positive/CP NN Experiment Runner | mode={args.mode} | exps={sorted(exps)}")
    print(f"Device: {gpu_name} | VRAM: {vram_gb:.1f} GB | CC: {cc} | PyTorch: {torch.__version__}")
    print("=" * 72)

    if args.mode == "smoke":
        exp1_steps = 25
        exp2_steps = 200
        exp2_batch = 32
    else:
        exp1_steps = 80 if vram_gb >= 14 else 40
        exp2_steps = 1200 if vram_gb >= 22 else (700 if vram_gb >= 14 else 300)
        exp2_batch = 64 if vram_gb >= 22 else 32

    t_start = time.time()
    timings = {}

    if 1 in exps:
        t0 = time.time()
        run_experiment_1(
            model_name=args.model,
            out_dir=out_dir,
            tuned_lens_steps=exp1_steps,
        )
        timings["exp1_seconds"] = round(time.time() - t0, 2)

    if 2 in exps:
        t0 = time.time()
        run_experiment_2(
            out_dir=out_dir,
            steps=exp2_steps,
            batch_size=exp2_batch,
            seed=args.seed,
        )
        timings["exp2_seconds"] = round(time.time() - t0, 2)

    if 3 in exps:
        t0 = time.time()
        run_experiment_3(
            out_dir=out_dir,
            seed=args.seed,
        )
        timings["exp3_seconds"] = round(time.time() - t0, 2)

    timings["stage_total_seconds"] = round(time.time() - t_start, 2)
    exps_sorted = sorted(exps)
    stage_tag = "_".join(str(e) for e in exps_sorted)
    stage_meta = {
        "mode": args.mode,
        "exps": exps_sorted,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "compute_capability": list(cc),
        "timings": timings,
    }
    # Write stage-specific metadata so sequential stage invocations never clobber prior stages
    (out_dir / f"run_meta_exp_{stage_tag}.json").write_text(
        json.dumps(stage_meta, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Also merge incrementally into cumulative run_meta.json preserving prior stage timings
    merged_path = out_dir / "run_meta.json"
    if merged_path.exists():
        prev = json.loads(merged_path.read_text(encoding="utf-8"))
    else:
        prev = {"stages": {}, "timings": {}, "completed_exps": []}
    prev["mode"] = args.mode
    prev["gpu_name"] = gpu_name
    prev["vram_gb"] = round(vram_gb, 2)
    prev["compute_capability"] = list(cc)
    prev.setdefault("stages", {})[stage_tag] = stage_meta
    merged_timings = prev.setdefault("timings", {})
    for k, v in timings.items():
        if k != "stage_total_seconds":
            merged_timings[k] = v
    merged_timings["cumulative_seconds"] = round(
        sum(v for k, v in merged_timings.items() if k.endswith("_seconds") and k != "cumulative_seconds"),
        2,
    )
    prev["completed_exps"] = sorted(set(prev.get("completed_exps", [])) | set(exps_sorted))
    merged_path.write_text(json.dumps(prev, indent=2, allow_nan=False), encoding="utf-8")

    print("\n=== ALL REQUESTED EXPERIMENTS FINISHED ===")
    print(json.dumps(stage_meta, indent=2))


if __name__ == "__main__":
    main()
