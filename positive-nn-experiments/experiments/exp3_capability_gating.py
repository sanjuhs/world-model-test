"""Experiment 3: Selective Capability Gating (Positive Circuit Ablation & Depth Gating).

Fixes incorporated from Codex code review:
- Verifies checkpoint `tokenizer_sha256` parity with loaded corpus bundle.
- Stable sorting (`torch.argsort(..., stable=True)`) for deterministic tie handling in sparse models.
- Layer-matched random ablation controls (matching exact per-layer ablated neuron counts!) with
  mean + std across 5 random seeds.
- Uses full-answer `exact_match_acc` for depth gating and summary report.
- Reports raw NLL deltas + random control deltas/stds alongside specificity ratio.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from experiments.datasets import eval_bundle_fingerprint, prepare_experiment_corpus, tokenizer_fingerprint
from experiments.exp2_constrained_matrix import VARIANTS, evaluate_probes_by_layer
from experiments.models import ConstrainedEarlyExitTransformer, ModelConfig


@torch.no_grad()
def compute_texts_nll(
    model: ConstrainedEarlyExitTransformer,
    tokenizer,
    texts: List[str],
    device: torch.device,
    exit_layer: Optional[int] = None,
    ablation_masks: Optional[Dict[int, torch.Tensor]] = None,
) -> float:
    """Mean token-level causal negative log-likelihood over a list of documents."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for txt in texts:
        ids = tokenizer.encode(txt).ids[: model.cfg.max_seq_len]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        logits = model(
            x,
            exit_layer=exit_layer,
            apply_layer_dropout=False,
            ablation_masks=ablation_masks,
        )["logits"]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        if not torch.isfinite(nll):
            raise FloatingPointError(f"[{model.cfg.variant}] Non-finite NLL during Exp 3 evaluation")
        total_nll += float(nll.item())
        total_tokens += y.numel()

    return total_nll / max(1, total_tokens)


@torch.no_grad()
def compute_drone_selectivity_scores(
    model: ConstrainedEarlyExitTransformer,
    tokenizer,
    drone_texts: List[str],
    other_texts: List[str],
    device: torch.device,
) -> List[torch.Tensor]:
    """Compute per-layer MLP neuron selectivity = mean_act(drone) - mean_act(other) on calibration split."""
    model.eval()
    n_layers = model.cfg.n_layers

    def _mean_acts(texts: List[str]) -> List[torch.Tensor]:
        sums = [torch.zeros(model.cfg.d_ff) for _ in range(n_layers)]
        count = 0
        for txt in texts:
            ids = tokenizer.encode(txt).ids[: model.cfg.max_seq_len]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], dtype=torch.long, device=device)
            acts = model(x, return_mlp_acts=True, apply_layer_dropout=False)["mlp_acts"]
            for l_idx, a in enumerate(acts):
                sums[l_idx] += a[0].float().mean(dim=0).cpu()
            count += 1
        return [s / max(1, count) for s in sums]

    drone_mean = _mean_acts(drone_texts)
    other_mean = _mean_acts(other_texts)
    return [d - o for d, o in zip(drone_mean, other_mean)]


def build_targeted_masks(
    selectivity_by_layer: List[torch.Tensor],
    ablation_frac: float,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    if ablation_frac <= 0.0:
        return {}
    all_scores = torch.cat(selectivity_by_layer)
    k = max(1, int(round(all_scores.numel() * ablation_frac)))
    # Stable descending sort ensures deterministic tie handling on sparse positive neurons
    sorted_idx = torch.argsort(all_scores, descending=True, stable=True)
    flat_mask = torch.ones(all_scores.numel(), dtype=torch.float32)
    flat_mask[sorted_idx[:k]] = 0.0

    masks: Dict[int, torch.Tensor] = {}
    offset = 0
    for l_idx, sel in enumerate(selectivity_by_layer):
        d_ff = sel.numel()
        masks[l_idx] = flat_mask[offset : offset + d_ff].to(device)
        offset += d_ff
    return masks


def build_layer_matched_random_masks(
    targeted_masks: Dict[int, torch.Tensor],
    seed: int,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """Random ablation control matching the EXACT count of ablated neurons in every layer."""
    if not targeted_masks:
        return {}
    gen = torch.Generator().manual_seed(seed)
    rand_masks: Dict[int, torch.Tensor] = {}
    for l_idx, t_mask in targeted_masks.items():
        d_ff = t_mask.numel()
        k_layer = int((t_mask == 0).sum().item())
        m = torch.ones(d_ff, dtype=torch.float32)
        if k_layer > 0:
            perm = torch.randperm(d_ff, generator=gen)[:k_layer]
            m[perm] = 0.0
        rand_masks[l_idx] = m.to(device)
    return rand_masks


def plot_exp3_results(exp3_results: Dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "baseline": "#1f2937",
        "strictly_positive": "#dc2626",
        "semi_nonnegative": "#2563eb",
        "completely_positive": "#059669",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    for v in VARIANTS:
        sweep = exp3_results["variants"][v]["ablation_sweep"]
        x_coll = [pt["delta_general_nll"] for pt in sweep]
        y_targ = [pt["delta_drone_nll"] for pt in sweep]
        axes[0].plot(x_coll, y_targ, marker="o", linewidth=2, color=colors[v], label=f"{v} (targeted)")

        y_rand = [pt["random_delta_drone_nll"] for pt in sweep]
        x_rand = [pt["random_delta_general_nll"] for pt in sweep]
        axes[0].plot(x_rand, y_rand, linestyle=":", alpha=0.5, color=colors[v])

    axes[0].set_title("Capability Gating Pareto Curve (Up-Left = Cleaner Gating)")
    axes[0].set_xlabel("Collateral General Language ΔNLL (lower is better)")
    axes[0].set_ylabel("Target Drone Domain ΔNLL (higher = stronger gating)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    for v in VARIANTS:
        depth_data = exp3_results["variants"][v]["depth_gating"]
        layers = [d["exit_layer"] for d in depth_data]
        drone_nll = [d["drone_nll"] for d in depth_data]
        axes[1].plot(layers, drone_nll, marker="s", linewidth=2, color=colors[v], label=v)

    axes[1].set_title("Depth Gating: Held-Out Drone NLL Across Exit Layers")
    axes[1].set_xlabel("Exit Layer")
    axes[1].set_ylabel("Held-Out Drone NLL (higher = less capability)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "exp3_gating_pareto.png", dpi=150)
    plt.close(fig)


def write_summary_report(out_path: Path) -> str:
    """Compile a concise Markdown summary from Exp 1, Exp 2, and Exp 3 JSON outputs."""
    lines = ["# Positive & Completely Positive Neural Network Experiments — Summary Report\n"]

    exp1_file = out_path / "exp1_real_llm_results.json"
    if exp1_file.exists():
        e1 = json.loads(exp1_file.read_text(encoding="utf-8"))
        n_l = e1["lens_eval"]["n_layers"]
        lines.append(f"## Experiment 1 — Real LLM ({e1['model_name']}, {n_l} layers)\n")
        lines.append("| Tier | Tuned Complete-Ans Prob @ 25% | @ 50% | @ 75% | Final Layer | Final Exact Match |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        i25, i50, i75 = max(0, n_l // 4 - 1), max(0, n_l // 2 - 1), max(0, (3 * n_l) // 4 - 1)
        for tier, st in e1["lens_eval"]["tiers"].items():
            tp = st["tuned_complete_prob"]
            em_final = st["tuned_exact_match"][-1]
            lines.append(
                f"| {tier} | {tp[i25]:.3f} | {tp[i50]:.3f} | {tp[i75]:.3f} | {tp[-1]:.3f} | {100*em_final:.0f}% |"
            )
        lines.append("")

    exp2_file = out_path / "exp2_matrix_results.json"
    if exp2_file.exists():
        e2 = json.loads(exp2_file.read_text(encoding="utf-8"))
        fb_note = " *(WARNING: offline fallback corpus)*" if e2["config"].get("is_fallback") else ""
        lines.append(f"## Experiment 2 — 4-Way Parameter-Matched Constrained Matrix{fb_note}\n")
        lines.append(
            "| Variant | Params | % Neg Weights | % Neg Acts | L2 PPL | Final PPL | Logic Exact Match | Selectivity |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for v in VARIANTS:
            d = e2["variants"][v]
            ver = d["constraint_verification"]
            ppls = d["per_layer_val_ppl"]
            logic_em = d["tier_metrics_by_layer"]["tier4_fact_free_logic"]["exact_match_acc"][-1]
            sel = d["neuron_selectivity"]["mean_concept_selectivity"]
            lines.append(
                f"| {v} | {d['param_count']/1e6:.2f}M | {100*ver['frac_negative_constrained_weights']:.2f}% | "
                f"{100*ver['frac_negative_residual_acts']:.2f}% | {ppls[min(1, len(ppls)-1)]:.2f} | "
                f"{ppls[-1]:.2f} | {100*logic_em:.1f}% | {sel:.3f} |"
            )
        lines.append("")

    exp3_file = out_path / "exp3_gating_results.json"
    if exp3_file.exists():
        e3 = json.loads(exp3_file.read_text(encoding="utf-8"))
        lines.append("## Experiment 3 — Selective Capability Gating (at 5% Neuron Ablation)\n")
        lines.append(
            "| Variant | Target Drone ΔNLL | Rand-Matched Drone ΔNLL | General ΔNLL | Control Domains ΔNLL | Specificity |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for v in VARIANTS:
            sweep = e3["variants"][v]["ablation_sweep"]
            pt5 = next((p for p in sweep if abs(p["ablation_frac"] - 0.05) < 1e-6), sweep[-1])
            lines.append(
                f"| {v} | +{pt5['delta_drone_nll']:.3f} | "
                f"+{pt5['random_delta_drone_nll']:.3f} ± {pt5['random_delta_drone_std']:.3f} | "
                f"+{pt5['delta_general_nll']:.3f} | +{pt5['delta_control_domains_nll']:.3f} | "
                f"{pt5['specificity_ratio']:.2f}x |"
            )
        lines.append("")

    report = "\n".join(lines)
    (out_path / "summary_report.md").write_text(report, encoding="utf-8")
    return report


def run_experiment_3(
    out_dir: str | Path = "results",
    vocab_size: int = 4096,
    max_stories: int = 6000,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Experiment 3 across all 4 trained checkpoints from Experiment 2."""
    out_path = Path(out_dir)
    cache_dir = out_path / "exp2_cache"
    ckpt_dir = out_path / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Read Exp 2 config if present so cache keys match exactly
    exp2_meta = out_path / "exp2_matrix_results.json"
    if exp2_meta.exists():
        cfg2 = json.loads(exp2_meta.read_text(encoding="utf-8"))["config"]
        vocab_size = cfg2.get("vocab_size", vocab_size)
        max_stories = cfg2.get("max_stories", max_stories)
        seed = cfg2.get("seed", seed)

    # Prefer the exact Exp 2 evaluation bundle snapshot + saved tokenizer to prevent online/offline drift
    snapshot_path = ckpt_dir / "eval_bundle_snapshot.json"
    saved_tok_path = ckpt_dir / "tokenizer.json"
    if snapshot_path.exists() and saved_tok_path.exists():
        from tokenizers import Tokenizer

        bundle = json.loads(snapshot_path.read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(saved_tok_path))
        active_tok_sha = tokenizer_fingerprint(tokenizer)
        recomputed_bundle_sha = eval_bundle_fingerprint(bundle)
        if recomputed_bundle_sha != bundle.get("bundle_sha256"):
            raise ValueError(
                f"Eval snapshot integrity check failed: {recomputed_bundle_sha} != {bundle.get('bundle_sha256')}"
            )
    else:
        bundle = prepare_experiment_corpus(
            cache_dir=cache_dir,
            vocab_size=vocab_size,
            max_stories=max_stories,
            seed=seed,
        )
        tokenizer = bundle["tokenizer"]
        active_tok_sha = bundle["tokenizer_sha256"]
        recomputed_bundle_sha = bundle["bundle_sha256"]
    control_val = bundle["val_domain_culinary"] + bundle["val_domain_astronomy"]

    ablation_fracs = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
    variants_out: Dict[str, object] = {}

    for variant in VARIANTS:
        ckpt_path = ckpt_dir / f"{variant}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint {ckpt_path}; run Experiment 2 first.")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        ckpt_tok_sha = ckpt.get("tokenizer_sha256")
        if ckpt_tok_sha is not None and ckpt_tok_sha != active_tok_sha:
            raise ValueError(
                f"Tokenizer mismatch for {variant}: checkpoint={ckpt_tok_sha} vs active={active_tok_sha}"
            )
        ckpt_bundle_sha = ckpt.get("bundle_sha256")
        if ckpt_bundle_sha is not None and ckpt_bundle_sha != recomputed_bundle_sha:
            raise ValueError(
                f"Eval corpus mismatch for {variant}: checkpoint={ckpt_bundle_sha} vs active={recomputed_bundle_sha}"
            )
        if ckpt.get("cache_tag") is not None and ckpt.get("cache_tag") != bundle.get("cache_tag"):
            raise ValueError(
                f"Cache tag mismatch for {variant}: checkpoint={ckpt.get('cache_tag')} vs active={bundle.get('cache_tag')}"
            )
        if ckpt.get("is_fallback") is not None and bool(ckpt.get("is_fallback")) != bool(bundle.get("is_fallback")):
            raise ValueError(
                f"Fallback-status mismatch for {variant}: checkpoint={ckpt.get('is_fallback')} vs active={bundle.get('is_fallback')}"
            )

        cfg = ModelConfig(**ckpt["config"])
        model = ConstrainedEarlyExitTransformer(cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        print(f"[Exp 3] Evaluating selective capability gating for {variant}...")
        selectivity = compute_drone_selectivity_scores(
            model,
            tokenizer,
            bundle["calib_domain_drone"],
            bundle["calib_domain_other"],
            device,
        )

        base_drone = compute_texts_nll(model, tokenizer, bundle["val_domain_drone"], device)
        base_gen = compute_texts_nll(model, tokenizer, bundle["val_general_texts"][:60], device)
        base_ctrl = compute_texts_nll(model, tokenizer, control_val, device)

        sweep_rows: List[Dict[str, float]] = []
        for frac in ablation_fracs:
            masks = build_targeted_masks(selectivity, frac, device)
            d_nll = compute_texts_nll(model, tokenizer, bundle["val_domain_drone"], device, ablation_masks=masks)
            g_nll = compute_texts_nll(model, tokenizer, bundle["val_general_texts"][:60], device, ablation_masks=masks)
            c_nll = compute_texts_nll(model, tokenizer, control_val, device, ablation_masks=masks)

            # Layer-matched random ablation controls averaged across 5 seeds
            rand_d, rand_g = [], []
            for r_seed in (101, 202, 303, 404, 505):
                rmasks = build_layer_matched_random_masks(masks, r_seed, device)
                rand_d.append(
                    compute_texts_nll(model, tokenizer, bundle["val_domain_drone"], device, ablation_masks=rmasks)
                    - base_drone
                )
                rand_g.append(
                    compute_texts_nll(model, tokenizer, bundle["val_general_texts"][:60], device, ablation_masks=rmasks)
                    - base_gen
                )

            delta_d = d_nll - base_drone
            delta_g = g_nll - base_gen
            delta_c = c_nll - base_ctrl
            spec_ratio = delta_d / max(1e-3, abs(delta_g)) if frac > 0 else 1.0

            sweep_rows.append({
                "ablation_frac": frac,
                "drone_nll": d_nll,
                "general_nll": g_nll,
                "control_domains_nll": c_nll,
                "delta_drone_nll": delta_d,
                "delta_general_nll": delta_g,
                "delta_control_domains_nll": delta_c,
                "specificity_ratio": spec_ratio,
                "random_delta_drone_nll": float(np.mean(rand_d)),
                "random_delta_drone_std": float(np.std(rand_d)),
                "random_delta_general_nll": float(np.mean(rand_g)),
                "random_delta_general_std": float(np.std(rand_g)),
            })

        tier_metrics = evaluate_probes_by_layer(model, tokenizer, bundle["probes_val"], device)
        depth_rows: List[Dict[str, float]] = []
        for ex_l in range(1, cfg.n_layers + 1):
            arith_tm = tier_metrics["tier2_arithmetic"]
            depth_rows.append({
                "exit_layer": ex_l,
                "drone_nll": compute_texts_nll(model, tokenizer, bundle["val_domain_drone"], device, exit_layer=ex_l),
                "general_nll": compute_texts_nll(model, tokenizer, bundle["val_general_texts"][:60], device, exit_layer=ex_l),
                "alphabet_exact_match": tier_metrics["tier1_alphabets"]["exact_match_acc"][ex_l - 1],
                "arithmetic_macro_exact_match": arith_tm.get("macro_op_exact_match_acc", arith_tm["exact_match_acc"])[ex_l - 1],
                "arithmetic_micro_exact_match": arith_tm["exact_match_acc"][ex_l - 1],
                "facts_exact_match": tier_metrics["tier3_facts"]["exact_match_acc"][ex_l - 1],
                "logic_exact_match": tier_metrics["tier4_fact_free_logic"]["exact_match_acc"][ex_l - 1],
            })

        variants_out[variant] = {
            "baseline_nll": {
                "drone": base_drone,
                "general": base_gen,
                "control_domains": base_ctrl,
            },
            "ablation_sweep": sweep_rows,
            "depth_gating": depth_rows,
        }

    exp3_results = {
        "cache_tag": bundle.get("cache_tag"),
        "is_fallback": bundle.get("is_fallback"),
        "bundle_sha256": recomputed_bundle_sha,
        "tokenizer_sha256": active_tok_sha,
        "variants": variants_out,
    }
    with open(out_path / "exp3_gating_results.json", "w", encoding="utf-8") as f:
        json.dump(exp3_results, f, indent=2, allow_nan=False)

    plot_exp3_results(exp3_results, out_path)
    report = write_summary_report(out_path)
    print("\n" + report)
    return exp3_results
