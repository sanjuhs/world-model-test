"""Experiment 2: Controlled 4-Way Constrained Transformer Matrix with LayerSkip Multi-Exit Loss.

Fixes incorporated from Codex code review:
- Parameter-matched capacity for `completely_positive` (scaled d_ff & cp_rank so all 4 variants
  match parameter count closely) + exact parameter counts reported in every summary.
- Full-answer exact match accuracy (greedy-decoding with boundary check) alongside separately
  labeled `first_token_acc`.
- Token-count weighted perplexity (reduction="sum" / total_tokens) instead of batch average.
- Identically seeded independent DataLoader per variant so all 4 models see identical batch order.
- Calibration-only inputs (zero validation domain leakage) for neuron selectivity computation.
- Saves `tokenizer_sha256` & `is_fallback` metadata into checkpoints for Experiment 3 parity.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments.datasets import NONCE_POOL_VAL, PackedLMDataset, encode_corpus, prepare_experiment_corpus
from experiments.models import ConstrainedEarlyExitTransformer, ModelConfig, VariantName


VARIANTS: Tuple[VariantName, ...] = (
    "baseline",
    "strictly_positive",
    "semi_nonnegative",
    "completely_positive",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_per_layer_perplexity(
    model: ConstrainedEarlyExitTransformer,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 32,
) -> List[float]:
    """Compute token-weighted held-out perplexity at every exit layer 1..n_layers."""
    model.eval()
    n_layers = model.cfg.n_layers
    loss_sums = np.zeros(n_layers, dtype=np.float64)
    total_tokens = 0

    for b_idx, (x, y) in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        out = model(x, return_all_exits=True, apply_layer_dropout=False)
        all_logits = out["all_logits"]
        flat_y = y.reshape(-1)
        total_tokens += flat_y.numel()
        for l_idx, logits in enumerate(all_logits):
            ce_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), flat_y, reduction="sum")
            loss_sums[l_idx] += float(ce_sum.item())

    mean_nll = loss_sums / max(1, total_tokens)
    ppls: List[float] = []
    for l_idx, loss in enumerate(mean_nll):
        val = float(loss)
        if not math.isfinite(val):
            raise FloatingPointError(f"[{model.cfg.variant}] Non-finite validation NLL at layer {l_idx + 1}")
        ppls.append(float(math.exp(min(20.0, val))))
    return ppls


def _truncate_at_eos(token_ids: List[int], eos_id: int) -> List[int]:
    """Truncate generated token IDs strictly before the first EOS token."""
    try:
        eos_pos = token_ids.index(eos_id)
        return token_ids[:eos_pos]
    except ValueError:
        return token_ids


def _extract_bounded_answer(decoded_continuation: str) -> str:
    """Extract the answer segment up to the first sentence/newline boundary, preserving decimal/comma/fraction
    continuations (so '12.5', '12,000', and '12/5' are NOT truncated to '12', while '12.' becomes '12').
    """
    text = decoded_continuation.split("<eos>")[0].split("\n")[0].strip()
    # Split ONLY on a period NOT immediately followed by a digit (sentence end vs. decimal point!)
    text = re.split(r"\.(?!\d)", text, maxsplit=1)[0].strip()
    return re.sub(r"\s+", " ", text).strip()


@torch.no_grad()
def evaluate_probes_by_layer(
    model: ConstrainedEarlyExitTransformer,
    tokenizer,
    probes_val: Dict[str, List[Tuple[str, str]]],
    device: torch.device,
    predictions_jsonl_path: Path | None = None,
    variant: str = "",
    seed: int = 42,
) -> Dict[str, Dict[str, List[float]]]:
    """Measure BOTH full-answer exact match (primary) AND first-token accuracy at every exit layer.

    Truncates generated token IDs strictly at first EOS before decoding so post-EOS tokens never
    corrupt answers. Optionally writes per-prompt trajectories to JSONL to track wrong->right vs
    right->wrong flips across depth.
    """
    model.eval()
    n_layers = model.cfg.n_layers
    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        eos_id = 3
    tier_metrics: Dict[str, Dict[str, List[float]]] = {}
    jsonl_records: List[Dict[str, object]] = []

    for tier_name, pairs in probes_val.items():
        first_tok_correct = np.zeros(n_layers, dtype=np.float64)
        exact_match_correct = np.zeros(n_layers, dtype=np.float64)
        total = 0

        # Bucket by exact prompt token length so batched decoding requires zero padding masks
        buckets: Dict[int, List[Tuple[int, str, List[int], int, str, int]]] = {}
        for p_idx, (prompt, answer) in enumerate(pairs):
            prompt_ids = tokenizer.encode(prompt).ids[-model.cfg.max_seq_len :]
            ans_ids = tokenizer.encode(" " + answer).ids
            if not prompt_ids or not ans_ids:
                continue
            expected_clean = re.sub(r"\s+", " ", answer).strip()
            buckets.setdefault(len(prompt_ids), []).append(
                (p_idx, prompt, prompt_ids, ans_ids[0], expected_clean, len(ans_ids) + 2)
            )
            total += 1

        # Also track per-operation accuracy for tier2_arithmetic (equal-operation macro avg alongside micro)
        op_correct: Dict[str, np.ndarray] = {}
        op_totals: Dict[str, int] = {}

        for seq_len, items in buckets.items():
            x = torch.tensor([it[2] for it in items], dtype=torch.long, device=device)
            targets_first = [it[3] for it in items]
            expected_strs = [it[4] for it in items]
            max_decode = max(it[5] for it in items)

            per_item_answers: List[List[str]] = [[] for _ in items]
            per_item_correct: List[List[bool]] = [[] for _ in items]

            out = model(x, return_all_exits=True, apply_layer_dropout=False)
            for l_idx, logits in enumerate(out["all_logits"]):
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"[{model.cfg.variant}] Non-finite probe logits at layer {l_idx + 1}")
                preds_first = torch.argmax(logits[:, -1, :], dim=-1).tolist()
                for pf, tf in zip(preds_first, targets_first):
                    if pf == tf:
                        first_tok_correct[l_idx] += 1.0

                gen = model.generate(
                    x,
                    max_new_tokens=max_decode,
                    exit_layer=l_idx + 1,
                    temperature=0.0,
                    eos_token_id=eos_id,
                )
                cont_batch = gen[:, seq_len:].tolist()
                for i_row, (cont_ids, exp_str) in enumerate(zip(cont_batch, expected_strs)):
                    cut_ids = _truncate_at_eos(cont_ids, eos_id)
                    pred_ans = _extract_bounded_answer(tokenizer.decode(cut_ids))
                    is_ok = (pred_ans == exp_str)
                    per_item_answers[i_row].append(pred_ans)
                    per_item_correct[i_row].append(is_ok)
                    if is_ok:
                        exact_match_correct[l_idx] += 1.0
                    if tier_name == "tier2_arithmetic":
                        prompt_str = items[i_row][1]
                        op_key = "+" if " + " in prompt_str else ("-" if " - " in prompt_str else "*")
                        if op_key not in op_correct:
                            op_correct[op_key] = np.zeros(n_layers, dtype=np.float64)
                            op_totals[op_key] = 0
                        if l_idx == 0:
                            op_totals[op_key] += 1
                        if is_ok:
                            op_correct[op_key][l_idx] += 1.0

            if predictions_jsonl_path is not None:
                for i_row, it in enumerate(items):
                    jsonl_records.append({
                        "prompt_id": f"{tier_name}_{it[0]}",
                        "tier": tier_name,
                        "variant": variant or model.cfg.variant,
                        "seed": seed,
                        "prompt": it[1],
                        "expected": it[4],
                        "answers": per_item_answers[i_row],
                        "correct": per_item_correct[i_row],
                    })

        entry: Dict[str, object] = {
            "exact_match_acc": (exact_match_correct / max(1, total)).tolist(),
            "micro_exact_match_acc": (exact_match_correct / max(1, total)).tolist(),
            "first_token_acc": (first_tok_correct / max(1, total)).tolist(),
            "n_samples": int(total),
        }
        if tier_name == "tier2_arithmetic" and op_correct:
            per_op = {op: (op_correct[op] / max(1, op_totals[op])).tolist() for op in sorted(op_correct.keys())}
            macro = np.mean([np.array(v) for v in per_op.values()], axis=0).tolist()
            entry["per_op_exact_match_acc"] = per_op
            entry["per_op_counts"] = {op: int(op_totals[op]) for op in sorted(op_totals.keys())}
            entry["macro_op_exact_match_acc"] = macro
        tier_metrics[tier_name] = entry

    if predictions_jsonl_path is not None:
        predictions_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(predictions_jsonl_path, "w", encoding="utf-8") as f:
            for rec in jsonl_records:
                f.write(json.dumps(rec) + "\n")

    return tier_metrics


@torch.no_grad()
def evaluate_neuron_selectivity(
    model: ConstrainedEarlyExitTransformer,
    tokenizer,
    concept_texts: Dict[str, List[str]],
    device: torch.device,
) -> Dict[str, object]:
    """Measure per-layer MLP activation sparsity and mean max concept selectivity on calibration texts."""
    model.eval()
    n_layers = model.cfg.n_layers
    cat_means: Dict[str, List[torch.Tensor]] = {}
    sparsity_accum = np.zeros(n_layers, dtype=np.float64)
    total_seqs = 0

    for cat_name, texts in concept_texts.items():
        layer_sums = [torch.zeros(model.cfg.d_ff) for _ in range(n_layers)]
        count = 0
        for txt in texts:
            ids = tokenizer.encode(txt).ids[: model.cfg.max_seq_len]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(x, return_mlp_acts=True, apply_layer_dropout=False)
            for l_idx, act in enumerate(out["mlp_acts"]):
                a = act[0].float().cpu()
                layer_sums[l_idx] += a.mean(dim=0)
                sparsity_accum[l_idx] += float((a <= 1e-6).float().mean().item())
            count += 1
            total_seqs += 1
        cat_means[cat_name] = [s / max(1, count) for s in layer_sums]

    cats = list(concept_texts.keys())
    layer_selectivity: List[float] = []
    for l_idx in range(n_layers):
        mat = torch.stack([cat_means[c][l_idx] for c in cats], dim=0)
        max_vals, _ = mat.max(dim=0)
        mean_other = (mat.sum(dim=0) - max_vals) / max(1, len(cats) - 1)
        active_mask = max_vals > 1e-4
        if active_mask.any():
            sel = ((max_vals[active_mask] - mean_other[active_mask]) / (max_vals[active_mask] + 1e-6)).mean()
            layer_selectivity.append(float(sel.item()))
        else:
            layer_selectivity.append(0.0)

    return {
        "layer_zero_sparsity": (sparsity_accum / max(1, total_seqs)).tolist(),
        "layer_concept_selectivity": layer_selectivity,
        "mean_concept_selectivity": float(np.mean(layer_selectivity)),
    }


def _build_variant_config(
    variant: VariantName,
    vocab_size: int,
    seq_len: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    d_ff: int,
) -> ModelConfig:
    """Build matched ModelConfig — scaling CP width/rank so total parameter counts closely match baseline."""
    if variant == "completely_positive":
        # Baseline per-block linear params: 4*d^2 + 2*d*d_ff.
        # CP per-block linear params:       d^2 + d*cp_rank + d*d_ff_cp.
        # Setting cp_rank = 2*d_model and d_ff_cp = 2*d_ff + d_model matches parameter count closely!
        return ModelConfig(
            vocab_size=vocab_size,
            max_seq_len=seq_len,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=2 * d_ff + d_model,
            cp_rank=2 * d_model,
            variant=variant,
            layer_dropout_max=0.2,
            l1_mlp_coef=1e-4,
        )
    return ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=seq_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        cp_rank=d_model,
        variant=variant,
        layer_dropout_max=0.2,
        l1_mlp_coef=1e-4,
    )


def train_single_variant(
    variant: VariantName,
    train_ds: PackedLMDataset,
    val_loader: DataLoader,
    bundle: Dict[str, object],
    cfg: ModelConfig,
    batch_size: int,
    steps: int,
    lr: float,
    device: torch.device,
    ckpt_dir: Path,
    seed: int = 42,
) -> Dict[str, object]:
    """Train one constrained Transformer variant with identically seeded batch ordering."""
    set_seed(seed)
    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=dl_gen)

    model = ConstrainedEarlyExitTransformer(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  [{variant:20s}] params={param_count:,} (d_ff={cfg.d_ff}, cp_rank={cfg.cp_rank})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        warmup = max(20, steps // 10)
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    t0 = time.time()
    history: List[Dict[str, float]] = []
    data_iter = iter(train_loader)
    model.train()

    for step in range(1, steps + 1):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            x, y = next(data_iter)

        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss, stats = model.compute_layerskip_loss(x, y, apply_layer_dropout=True)
        # Guard BEFORE backward & step so non-finite losses/grads never corrupt model parameters!
        if not torch.isfinite(loss):
            raise FloatingPointError(f"[{variant}] Non-finite training loss before backward at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        model.enforce_constraints()
        scheduler.step()

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            # Keep final_layer_loss strictly as depth-L CE (None if depth L did not execute — never substitute shallower CE!)
            fl_loss = stats["final_layer_loss"]
            if not math.isfinite(stats["total_loss"]):
                raise FloatingPointError(f"[{variant}] Non-finite training loss at step {step}")
            history.append({
                "step": float(step),
                "total_loss": stats["total_loss"],
                "final_layer_executed": bool(stats["final_layer_executed"]),
                "actual_max_executed_depth": int(stats["actual_max_executed_depth"]),
                "final_layer_loss": fl_loss,
                "layer1_loss": stats["layer1_loss"],
            })
            fl_str = f"{fl_loss:.3f}" if fl_loss is not None else "dropped"
            print(
                f"  [{variant:20s}] step {step:4d}/{steps} | "
                f"total={stats['total_loss']:.3f} | L1={stats['layer1_loss']:.3f} | "
                f"L{cfg.n_layers}={fl_str}"
            )

    elapsed = time.time() - t0
    tokenizer = bundle["tokenizer"]
    eos_id = tokenizer.token_to_id("<eos>")
    if eos_id is None:
        eos_id = 3

    sample_x, _ = next(iter(val_loader))
    verify = model.verify_constraints(sample_x[:4].to(device))
    layer_ppl = evaluate_per_layer_perplexity(model, val_loader, device)
    pred_jsonl = ckpt_dir.parent / f"exp2_predictions_{variant}.jsonl"
    tier_metrics = evaluate_probes_by_layer(
        model,
        tokenizer,
        bundle["probes_val"],
        device,
        predictions_jsonl_path=pred_jsonl,
        variant=variant,
        seed=seed,
    )

    # Strictly calibration-only texts for neuron selectivity (zero val leakage!)
    concept_texts = {
        "alphabets": [f"{p} {a}." for p, a in bundle["probes_calib"]["tier1_alphabets"][:16]],
        "arithmetic": [f"{p} {a}." for p, a in bundle["probes_calib"]["tier2_arithmetic"][:16]],
        "facts": [f"{p} {a}." for p, a in bundle["probes_calib"]["tier3_facts"][:16]],
        "logic": [f"{p} {a}." for p, a in bundle["probes_calib"]["tier4_fact_free_logic"][:16]],
        "drone": bundle["calib_domain_drone"][:16],
        "other_domains": bundle["calib_domain_control"][:16],
    }
    selectivity = evaluate_neuron_selectivity(model, tokenizer, concept_texts, device)

    n0, n1, n2 = NONCE_POOL_VAL[0], NONCE_POOL_VAL[1], NONCE_POOL_VAL[2]
    gen_prompts = [
        ("alphabet", "Alphabet sequence: A B C D ->"),
        ("fact", "Fact: The capital of France is"),
        ("logic", f"Logic: {n0} is heavier than {n1}. {n1} is heavier than {n2}. Heaviest:"),
        ("story", "Once upon a time, a little dog"),
    ]
    prog_gens: Dict[str, Dict[str, str]] = {}
    for label, prompt in gen_prompts:
        prog_gens[label] = {"prompt": prompt}
        ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
        for ex_l in (2, 4, 6, cfg.n_layers):
            if ex_l <= cfg.n_layers:
                out_ids = model.generate(
                    ids,
                    max_new_tokens=14,
                    exit_layer=ex_l,
                    temperature=0.0,
                    eos_token_id=eos_id,
                )
                cut_ids = _truncate_at_eos(out_ids[0, ids.size(1) :].tolist(), eos_id)
                gen_txt = tokenizer.decode(cut_ids)
                prog_gens[label][f"layer_{ex_l}"] = gen_txt.strip()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Persist exact tokenizer AND evaluation bundle snapshot alongside checkpoints so Exp 3 verifies full parity
    tokenizer.save(str(ckpt_dir / "tokenizer.json"))
    eval_snapshot = {
        "cache_tag": bundle["cache_tag"],
        "is_fallback": bundle["is_fallback"],
        "tokenizer_sha256": bundle["tokenizer_sha256"],
        "bundle_sha256": bundle["bundle_sha256"],
        "val_general_texts": bundle["val_general_texts"],
        "val_domain_drone": bundle["val_domain_drone"],
        "val_domain_culinary": bundle["val_domain_culinary"],
        "val_domain_astronomy": bundle["val_domain_astronomy"],
        "calib_domain_drone": bundle["calib_domain_drone"],
        "calib_domain_other": bundle["calib_domain_other"],
        "probes_val": bundle["probes_val"],
    }
    with open(ckpt_dir / "eval_bundle_snapshot.json", "w", encoding="utf-8") as f:
        json.dump(eval_snapshot, f, allow_nan=False)
    torch.save(
        {
            "config": cfg.to_dict(),
            "tokenizer_sha256": bundle["tokenizer_sha256"],
            "bundle_sha256": bundle["bundle_sha256"],
            "cache_tag": bundle["cache_tag"],
            "is_fallback": bundle["is_fallback"],
            "state_dict": model.state_dict(),
        },
        ckpt_dir / f"{variant}.pt",
    )

    return {
        "variant": variant,
        "param_count": param_count,
        "train_seconds": elapsed,
        "history": history,
        "constraint_verification": verify,
        "per_layer_val_ppl": layer_ppl,
        "tier_metrics_by_layer": tier_metrics,
        "neuron_selectivity": selectivity,
        "progressive_generations": prog_gens,
    }


def plot_exp2_results(exp2_results: Dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    variants_data = exp2_results["variants"]
    n_layers = exp2_results["config"]["n_layers"]
    layers_x = np.arange(1, n_layers + 1)

    colors = {
        "baseline": "#1f2937",
        "strictly_positive": "#dc2626",
        "semi_nonnegative": "#2563eb",
        "completely_positive": "#059669",
    }

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for v in VARIANTS:
        d = variants_data[v]
        lbl = f"{v} ({d['param_count']/1e6:.2f}M)"
        steps = [h["step"] for h in d["history"]]
        losses = [
            float(h["final_layer_loss"]) if h["final_layer_loss"] is not None else float("nan")
            for h in d["history"]
        ]
        axes[0].plot(steps, losses, marker="o", label=lbl, color=colors[v], linewidth=2)
        axes[1].plot(layers_x, d["per_layer_val_ppl"], marker="o", label=lbl, color=colors[v], linewidth=2)
        axes[2].plot(
            layers_x,
            d["neuron_selectivity"]["layer_concept_selectivity"],
            marker="s",
            label=lbl,
            color=colors[v],
            linewidth=2,
        )

    axes[0].set_title("Final-Layer Training Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[1].set_title("LayerSkip Exit Perplexity by Depth (Token-Weighted)")
    axes[1].set_xlabel("Exit Layer")
    axes[1].set_ylabel("Validation Perplexity (lower is better)")
    axes[2].set_title("MLP Concept Selectivity by Layer (Calib Split)")
    axes[2].set_xlabel("Layer")
    axes[2].set_ylabel("Mean Selectivity Index")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "exp2_training_and_exits.png", dpi=150)
    plt.close(fig)

    tier_keys = ["tier1_alphabets", "tier2_arithmetic", "tier3_facts", "tier4_fact_free_logic"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for ax, t_key in zip(axes.flat, tier_keys):
        for v in VARIANTS:
            tm = variants_data[v]["tier_metrics_by_layer"][t_key]
            accs = tm.get("macro_op_exact_match_acc", tm["exact_match_acc"])
            ax.plot(layers_x, accs, marker="o", label=v, color=colors[v], linewidth=2)
        subtitle = "Equal-Op Macro Exact Match" if t_key == "tier2_arithmetic" else "Full-Answer Exact Match"
        ax.set_title(f"{t_key.replace('_', ' ').title()} ({subtitle})")
        ax.set_xlabel("Exit Layer")
        ax.set_ylabel("Exact Match Accuracy")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "exp2_tier_by_layer.png", dpi=150)
    plt.close(fig)


def run_experiment_2(
    out_dir: str | Path = "results",
    steps: int = 800,
    batch_size: int = 32,
    seq_len: int = 128,
    d_model: int = 256,
    n_layers: int = 8,
    n_heads: int = 4,
    d_ff: int = 512,
    vocab_size: int = 4096,
    max_stories: int = 6000,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Experiment 2 end-to-end for all 4 parameter-matched architectures."""
    out_path = Path(out_dir)
    cache_dir = out_path / "exp2_cache"
    ckpt_dir = out_path / "checkpoints"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    print(f"[Exp 2] Preparing versioned corpus & train-only BPE tokenizer (vocab={vocab_size})...")
    bundle = prepare_experiment_corpus(
        cache_dir=cache_dir,
        vocab_size=vocab_size,
        max_stories=max_stories,
        seed=seed,
    )
    tokenizer = bundle["tokenizer"]
    actual_vocab = tokenizer.get_vocab_size()

    train_ids = encode_corpus(tokenizer, bundle["train_texts"])
    val_ids = encode_corpus(tokenizer, bundle["val_general_texts"])

    train_ds = PackedLMDataset(train_ids, seq_len=seq_len)
    val_ds = PackedLMDataset(val_ids, seq_len=seq_len)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(
        f"[Exp 2] Train blocks={len(train_ds)}, Val blocks={len(val_ds)}, "
        f"is_fallback={bundle['is_fallback']}, tok_sha={bundle['tokenizer_sha256']}, "
        f"device={device}, steps={steps}"
    )

    variants_out: Dict[str, object] = {}
    for variant in VARIANTS:
        print(f"\n[Exp 2] === Training variant: {variant} ===")
        cfg = _build_variant_config(
            variant=variant,
            vocab_size=actual_vocab,
            seq_len=seq_len,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
        )
        variants_out[variant] = train_single_variant(
            variant=variant,
            train_ds=train_ds,
            val_loader=val_loader,
            bundle=bundle,
            cfg=cfg,
            batch_size=batch_size,
            steps=steps,
            lr=lr,
            device=device,
            ckpt_dir=ckpt_dir,
            seed=seed,
        )

    exp2_results = {
        "config": {
            "steps": steps,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_ff": d_ff,
            "vocab_size": actual_vocab,
            "max_stories": max_stories,
            "lr": lr,
            "seed": seed,
            "is_fallback": bundle["is_fallback"],
            "tokenizer_sha256": bundle["tokenizer_sha256"],
            "bundle_sha256": bundle["bundle_sha256"],
        },
        "variants": variants_out,
    }

    with open(out_path / "exp2_matrix_results.json", "w", encoding="utf-8") as f:
        json.dump(exp2_results, f, indent=2, allow_nan=False)

    plot_exp2_results(exp2_results, out_path)
    print(f"\n[Exp 2] Complete! Saved checkpoints, metrics & plots to {out_path}")
    return exp2_results
