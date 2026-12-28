"""Read-only mechanistic investigation of shuffling (growing64 vs mixed64) and
earlier-context use across frozen 8-layer positive_lab checkpoints.

Compares 15 frozen stage-4 (8-layer, width-64) checkpoints:
  - growing64 : C, signed (seeds 101, 202, 303)
  - mixed64   : C, signed (seeds 101, 202, 303)
  - tied64    : tied_B    (seeds 101, 202, 303)

Scores val_1..val_4 with frozen weights on one CPU thread. Only the suffix
controls use train_1. The test split is never opened.
  1. Full-validation CE and matched-suffix prefix-permutation gains.
  2. Common stratified sample for attention, representation and MLP diagnostics
     and causal interventions. The output records actual sample sizes and splits
     initial from continuation windows. Only initial windows start with BOS.
"""
from __future__ import annotations

import os

# Enforce 1-thread CPU cap and suppress bytecode writes to existing directories.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from curriculum.loader import BOS, DATA, EOS, IGNORE, PAD, _pad, windows
from positive_lab.context_check import SEED as PROBE_SEED, bigram_control, make_probe, metrics as probe_metrics
from positive_lab.long_context import suffix_control, suffix_probe
from positive_lab.network import rms, unit
from positive_lab.progression import ProgressiveLM, RUNS, VOCAB
from positive_lab.tied_lm import TiedLM

OUT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = OUT_DIR / "results_bos_v2.json"
DEFAULT_SAMPLE_PER_STAGE = 150

MODEL_SPECS: List[Tuple[str, str]] = [
    ("growing64", "C"),
    ("mixed64", "C"),
    ("growing64", "signed"),
    ("mixed64", "signed"),
    ("tied64", "tied_B"),
]
SEEDS: Tuple[int, ...] = (101, 202, 303)


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _build_probe_window_map(rows, suffix_len: int):
    """Build exact window->(pos, probe_idx) mapping identical to context_check.make_probe (len=1)
    and long_context.suffix_probe (len=4, 8), verifying bit-for-bit equality against them.
    """
    groups = defaultdict(list)
    pairs = []
    for w_idx, (source, stage, mode, x, y) in enumerate(rows):
        pairs.append((x, y))
        valid = np.flatnonzero(y != IGNORE)
        for pos in valid[valid >= suffix_len]:
            if suffix_len == 1:
                key = (source, stage, mode, int(pos), int(x[pos]))
            else:
                key = (source, stage, mode, int(pos), x[pos + 1 - suffix_len : pos + 1].astype("<u2").tobytes())
            groups[key].append(w_idx)

    rng = random.Random(PROBE_SEED)
    win_coords: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    cur = 0
    for key, members in groups.items():
        if len(members) < 2:
            continue
        rng.shuffle(members)
        pos = key[3]
        for w_idx in members:
            win_coords[w_idx].append((pos, cur))
            cur += 1
    return win_coords, cur


def _batch_windows(rows, window_indices: List[int], batch_size: int = 24):
    order = sorted(window_indices, key=lambda idx: len(rows[idx][3]))
    out = []
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        x_np, y_np = _pad([(rows[i][3], rows[i][4]) for i in idxs])
        stages = np.array([rows[i][1] for i in idxs], dtype=np.int64)
        modes = [rows[i][2] for i in idxs]
        out.append((idxs, torch.from_numpy(x_np), torch.from_numpy(y_np), stages, modes))
    return out


def _window_counts(batches):
    counts = {k: dict(windows=0, targets=0, p9_targets=0) for k in ("initial", "continuation")}
    for _, x, y, _, _ in batches:
        initial = x[:, 0] == BOS
        for kind, selected in (("initial", initial), ("continuation", ~initial)):
            valid = y[selected] != IGNORE
            counts[kind]["windows"] += int(selected.sum())
            counts[kind]["targets"] += int(valid.sum())
            counts[kind]["p9_targets"] += int(valid[:, 9:].sum())
    return counts


def load_validation_data(sample_per_stage: int = DEFAULT_SAMPLE_PER_STAGE):
    """Load full val_1..val_4 (manifest-verified, zero test access) + stratified common sample."""
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    verified_hashes = {}
    rows = []  # (source, stage, mode, x, y)
    record_counts = defaultdict(int)
    mode_counts = defaultdict(int)
    sample_window_indices: List[int] = []
    sample_record_counts = defaultdict(int)
    sample_mode_counts = defaultdict(int)
    sample_targets = 0
    total_targets = 0

    for stage in range(1, 5):
        for ext in ("bin", "jsonl"):
            fname = f"val_{stage}.{ext}"
            digest = _sha256(DATA / fname)
            assert digest == manifest["sha256"][fname], f"SHA-256 mismatch for {fname}"
            verified_hashes[fname] = digest

        stream = np.memmap(DATA / f"val_{stage}.bin", mode="r", dtype="<u2")
        offset = 0
        rec_in_stage = 0
        with (DATA / f"val_{stage}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if (row["stage"], row["lesson"], row["split"], row["offset"]) != (stage, stage, "val", offset):
                    raise ValueError(f"Unexpected validation row metadata in val_{stage}")
                in_sample = rec_in_stage < sample_per_stage
                rec_in_stage += 1
                record_counts[stage] += 1
                mode_counts[row["mode"]] += 1
                if in_sample:
                    sample_record_counts[stage] += 1
                    sample_mode_counts[row["mode"]] += 1
                end = offset + row["tokens"]
                for x, y in windows(stream[offset:end], row["mode"], 128):
                    w_idx = len(rows)
                    rows.append((row["source"], stage, row["mode"], x, y))
                    n_tok = int((y != IGNORE).sum())
                    total_targets += n_tok
                    if in_sample:
                        sample_window_indices.append(w_idx)
                        sample_targets += n_tok
                offset = end
        assert offset == len(stream), f"Trailing tokens in val_{stage}"

    # Full-val batches + exact window maps for single-pass probe1, probe4, probe8 scoring
    full_batches = _batch_windows(rows, list(range(len(rows))), batch_size=24)
    sample_batches = _batch_windows(rows, sample_window_indices, batch_size=24)

    probe1 = make_probe(rows)
    probe4, suf4 = suffix_probe(rows, 4)
    probe8, suf8 = suffix_probe(rows, 8)
    wmap1, n1 = _build_probe_window_map(rows, 1)
    wmap4, n4 = _build_probe_window_map(rows, 4)
    wmap8, n8 = _build_probe_window_map(rows, 8)
    assert n1 == len(probe1.gold) and n4 == len(probe4.gold) and n8 == len(probe8.gold)

    # Build matched-prefix probes on the stratified sample for counterfactual probe deltas.
    sample_rows = [rows[i] for i in sample_window_indices]
    s_probe1 = make_probe(sample_rows)
    s_probe4, s_suf4 = suffix_probe(sample_rows, 4)
    s_wmap1, sn1 = _build_probe_window_map(sample_rows, 1)
    s_wmap4, sn4 = _build_probe_window_map(sample_rows, 4)
    assert sn1 == len(s_probe1.gold) and sn4 == len(s_probe4.gold)

    # Map original window index -> sample_rows index
    orig_to_sample_idx = {orig_w: s_i for s_i, orig_w in enumerate(sample_window_indices)}

    # Null suffix controls fitted on stage-1 train only
    train1 = np.fromfile(DATA / "train_1.bin", dtype="<u2")
    ctrl1 = bigram_control(probe1, train1, vocab=VOCAB)
    ctrl4 = suffix_control(probe4, suf4, train1, vocab=VOCAB)
    ctrl8 = suffix_control(probe8, suf8, train1, vocab=VOCAB)
    s_ctrl1 = bigram_control(s_probe1, train1, vocab=VOCAB)
    s_ctrl4 = suffix_control(s_probe4, s_suf4, train1, vocab=VOCAB)
    assert ctrl1["gain"] == 0.0 and ctrl4["gain"] == 0.0 and ctrl8["gain"] == 0.0
    assert s_ctrl1["gain"] == 0.0 and s_ctrl4["gain"] == 0.0

    # Precompute per-batch gather arrays for full_batches (probe1, probe4, probe8)
    def _precompute_gathers(batch_list, wmap, remap=None):
        gathers = []
        for idxs, x, _, _, _ in batch_list:
            T = x.shape[1]
            flats, targets = [], []
            for b_i, orig_w in enumerate(idxs):
                key_w = orig_w if remap is None else remap[orig_w]
                for pos, p_idx in wmap.get(key_w, ()):
                    flats.append(b_i * T + pos)
                    targets.append(p_idx)
            if flats:
                gathers.append((torch.tensor(flats, dtype=torch.long), np.array(targets, dtype=np.int64)))
            else:
                gathers.append(None)
        return gathers

    full_gathers = {
        "last1": (probe1, _precompute_gathers(full_batches, wmap1)),
        "last4": (probe4, _precompute_gathers(full_batches, wmap4)),
        "last8": (probe8, _precompute_gathers(full_batches, wmap8)),
    }
    sample_gathers = {
        "last1": (s_probe1, _precompute_gathers(sample_batches, s_wmap1, remap=orig_to_sample_idx)),
        "last4": (s_probe4, _precompute_gathers(sample_batches, s_wmap4, remap=orig_to_sample_idx)),
    }

    meta = {
        "splits_used": ["val_1", "val_2", "val_3", "val_4"],
        "test_split_accessed": False,
        "full_validation": {
            "records_by_stage": {str(k): int(v) for k, v in sorted(record_counts.items())},
            "total_records": int(sum(record_counts.values())),
            "total_windows": len(rows),
            "mode_records": dict(sorted(mode_counts.items())),
            "total_targets": int(total_targets),
        },
        "common_stratified_sample": {
            "selection_rule": f"first {sample_per_stage} records per validation stage (val_1..val_4) in build order",
            "by_window": _window_counts(sample_batches),
            "records_by_stage": {str(k): int(v) for k, v in sorted(sample_record_counts.items())},
            "total_records": int(sum(sample_record_counts.values())),
            "total_windows": len(sample_window_indices),
            "mode_records": dict(sorted(sample_mode_counts.items())),
            "total_targets": int(sample_targets),
        },
        "verified_sha256": verified_hashes,
        "full_probes_meta": {
            "last1": probe1.metadata,
            "last4": probe4.metadata,
            "last8": probe8.metadata,
        },
        "sample_probes_meta": {
            "last1": s_probe1.metadata,
            "last4": s_probe4.metadata,
        },
        "null_suffix_controls_stage1_train": {
            "full_last1_bigram": ctrl1,
            "full_last4_suffix": ctrl4,
            "full_last8_suffix": ctrl8,
            "sample_last1_bigram": s_ctrl1,
            "sample_last4_suffix": s_ctrl4,
        },
    }
    return full_batches, sample_batches, full_gathers, sample_gathers, meta


def load_checkpoint(tag: str, kind: str, seed: int):
    path = RUNS / tag / f"{kind}_{seed}_s4.pt"
    digest = _sha256(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["kind"] == kind and ck["seed"] == seed and ck["stage"] == 4 and ck["depth"] == 8 and ck["width"] == 64
    net = TiedLM(kind, ck["width"], ck["depth"]) if kind == "tied_B" else ProgressiveLM(kind, ck["width"], ck["depth"])
    net.load_state_dict(ck["weights"])
    net.eval()
    return net, ck, digest


# ---------------------------------------------------------------------------
# Instrumented Forward Pass with Exact Parity & Counterfactual Interventions
# ---------------------------------------------------------------------------

def block_forward_instrumented(
    layer,
    x: torch.Tensor,
    *,
    mode: str = "clean",
    bos_keys: Optional[torch.Tensor] = None,
    return_details: bool = False,
):
    n, t, d = x.shape
    h_cnt = layer.heads
    hd = d // h_cnt

    def split_heads(v: torch.Tensor) -> torch.Tensor:
        return v.view(n, t, h_cnt, hd).transpose(1, 2)

    q = unit(split_heads(x @ layer.q))
    k = q if layer.cp else unit(split_heads(x @ layer.k))
    content_scores = 12.0 * (q @ k.transpose(-2, -1))  # (n, H, t, t)
    dist_mat = layer.distance[:t, :t]
    bias_scores = 4.0 * layer.bias[:, dist_mat]  # (H, t, t)

    if mode == "zero_content":
        logits = bias_scores.unsqueeze(0).expand_as(content_scores)
    elif mode == "zero_bias":
        logits = content_scores
    else:
        logits = content_scores + bias_scores

    mask = layer.mask[:t, :t]
    if mode == "noop_mask":
        mask = mask * (dist_mat < 128).to(mask.dtype)
    elif mode in ("no_bos", "horizon_d4_plus_bos"):
        if bos_keys is None:
            raise ValueError("BOS interventions require a key mask computed from input token IDs")
        # (batch, 1, query, key). A continuation starts with an ordinary token.
        causal = mask.bool()
        if mode == "no_bos":
            keep = causal & ~bos_keys
            # At positions 0 and 1, key 0 is the only allowed key.
            mask = torch.where(keep.any(dim=-1, keepdim=True), keep, causal)
        else:
            mask = causal & ((dist_mat <= 4) | bos_keys)
    elif mode == "horizon_d1":
        m = mask * (dist_mat <= 1).to(mask.dtype)
        m[0, 0] = 1.0
        mask = m
    elif mode == "horizon_d4":
        m = mask * (dist_mat <= 4).to(mask.dtype)
        m[0, 0] = 1.0
        mask = m
    elif mode == "horizon_d8":
        m = mask * (dist_mat <= 8).to(mask.dtype)
        m[0, 0] = 1.0
        mask = m

    masked_logits = logits.masked_fill(mask == 0, float("-inf"))
    a = F.softmax(masked_logits, dim=-1)

    if mode == "avg_earlier_ge5" and t > 5:
        # Surgical bag-of-words counterfactual on d >= 5:
        # Preserve EXACT attention weights on d <= 4 AND exact total mass on d >= 5,
        # but redistribute d >= 5 mass uniformly over all keys with d >= 5 (destroying selective
        # earlier-token retrieval while keeping the exact recent/earlier ratio & diffuse average).
        early_mask = (mask > 0) & (dist_mat >= 5)  # (t, t), nonempty for rows >= 5
        early_cnt = early_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(a.dtype)  # (t, 1)
        early_mass = (a * early_mask).sum(dim=-1, keepdim=True)  # (n, H, t, 1)
        a = torch.where(early_mask.view(1, 1, t, t), early_mass / early_cnt.view(1, 1, t, 1), a)

    values = split_heads(x if layer.cp else x @ layer.v)
    mixed = (a @ values).transpose(1, 2).reshape(n, t, d)
    delta = (mixed @ layer.vo) @ layer.vo.T if layer.cp else mixed @ layer.o
    att_update = rms(delta)
    u = rms(x + (0.0 if mode == "no_attention" else 1.0) * att_update)

    z = u @ layer.up
    if layer.kind in ("A", "C"):
        h = torch.relu(z - layer.threshold.detach())
    elif layer.kind == "B":
        groups = z.reshape(n, t, -1, 8).square()
        h = (groups / (0.5 + groups.sum(-1, keepdim=True))).reshape(n, t, -1)
    else:
        h = torch.relu(z)
    out = h @ (layer.up.T if layer.cp else layer.down)
    y = rms(u + (0.0 if mode == "no_mlp" else 0.35) * rms(out))

    if not return_details:
        return y, None
    return y, {
        "a": a,
        "content_scores": content_scores,
        "bias_scores": bias_scores,
        "att_update": att_update,
        "x_out": y,
        "h": h,
        "z": z,
        "q": q,
    }


def encode_with_intervention(
    net,
    ids: torch.Tensor,
    *,
    mode: str = "clean",
    layer_subset: Optional[set] = None,
    return_details: bool = False,
):
    x = rms(net.embedding[ids])
    bos_keys = (ids == BOS)[:, None, None, :]
    states = []
    details = []
    for i, layer in enumerate(net.layers):
        l_mode = mode if (layer_subset is None or i in layer_subset) else "clean"
        z, det = block_forward_instrumented(layer, x, mode=l_mode, bos_keys=bos_keys, return_details=return_details)
        g = net.gain[i].item()
        x = z if g == 1.0 else (1.0 - g) * x + g * z
        states.append(x)
        if return_details:
            details.append(det)
    return states, details


# ---------------------------------------------------------------------------
# Pass 1: Single Shared Full-Validation Pass (CE + Exact last-1/4/8 Probes)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_full_val_and_probes(net, full_batches, full_gathers) -> Tuple[Dict[str, object], Dict[str, object]]:
    # Parity check against native net.encode() on batch 0
    _, x0, _, _, _ = full_batches[0]
    ref_states, _ = net.encode(x0[:4])
    ref_logits = net.logits(ref_states[-1])
    chk_states, _ = encode_with_intervention(net, x0[:4], mode="clean", return_details=False)
    chk_logits = net.logits(chk_states[-1])
    max_parity_err = float((ref_logits - chk_logits).abs().max().item())
    assert max_parity_err < 1e-4, f"Forward parity error: {max_parity_err}"

    ce_stage = np.zeros(5, dtype=np.float64)
    cnt_stage = np.zeros(5, dtype=np.int64)
    ce_mode = defaultdict(float)
    cnt_mode = defaultdict(int)
    pos_ce = np.zeros(4, dtype=np.float64)
    pos_cnt = np.zeros(4, dtype=np.int64)

    probe_bufs = {}
    for pname, (probe_obj, _) in full_gathers.items():
        n = len(probe_obj.gold)
        probe_bufs[pname] = {
            "actual": np.full(n, np.nan, dtype=np.float64),
            "shuffled": np.full(n, np.nan, dtype=np.float64),
            "margin": np.full(n, np.nan, dtype=np.float64),
            "prediction": np.full(n, -1, dtype=np.int64),
        }

    for b_idx, (_, x, y, stages, modes) in enumerate(full_batches):
        valid = y != IGNORE
        B, T = x.shape
        states, _ = encode_with_intervention(net, x, mode="clean", return_details=False)
        last_state = states[-1]  # (B, T, d)

        # Full CE on all valid tokens
        lg_valid = net.logits(last_state[valid])
        losses = F.cross_entropy(lg_valid, y[valid], reduction="none").double().numpy()
        ce_stage[0] += float(losses.sum())
        cnt_stage[0] += int(losses.size)

        stage_grid = torch.from_numpy(stages)[:, None].expand(B, T)
        vs = stage_grid[valid].numpy()
        for s_id in (1, 2, 3, 4):
            sm = vs == s_id
            if sm.any():
                ce_stage[s_id] += float(losses[sm].sum())
                cnt_stage[s_id] += int(sm.sum())

        val_np = valid.numpy()
        loss_mat = np.zeros((B, T), dtype=np.float64)
        loss_mat[val_np] = losses
        for bi, md in enumerate(modes):
            bm = val_np[bi]
            ce_mode[md] += float(loss_mat[bi, bm].sum())
            cnt_mode[md] += int(bm.sum())

        p_np = np.arange(T)[None, :]
        for pi, cond in enumerate([p_np == 0, (p_np >= 1) & (p_np <= 4), (p_np >= 5) & (p_np <= 8), p_np >= 9]):
            cm = val_np & cond
            if cm.any():
                pos_ce[pi] += float(loss_mat[cm].sum())
                pos_cnt[pi] += int(cm.sum())

        # Shared single-pass scoring for last1, last4, last8 probes
        flat_state = last_state.flatten(0, 1)
        for pname, (probe_obj, gather_list) in full_gathers.items():
            g_item = gather_list[b_idx]
            if g_item is None:
                continue
            flat_idx, tgt_idx = g_item
            scores = net.logits(flat_state.index_select(0, flat_idx))
            vals, ids = scores.topk(2, dim=-1)
            buf = probe_bufs[pname]
            buf["prediction"][tgt_idx] = ids[:, 0].numpy()
            buf["margin"][tgt_idx] = (vals[:, 0] - vals[:, 1]).numpy()
            y_pair = np.stack((probe_obj.gold[tgt_idx], probe_obj.gold[probe_obj.perm[tgt_idx]]), axis=1)
            nll = -scores.log_softmax(-1).gather(1, torch.from_numpy(y_pair))
            buf["actual"][tgt_idx], buf["shuffled"][tgt_idx] = nll.double().numpy().T

    probe_results = {}
    for pname, (probe_obj, _) in full_gathers.items():
        buf = probe_bufs[pname]
        assert np.isfinite(buf["actual"]).all() and np.isfinite(buf["shuffled"]).all()
        probe_results[pname] = probe_metrics(probe_obj, buf["actual"], buf["shuffled"], buf["prediction"], buf["margin"])

    ce_all = float(ce_stage[0] / cnt_stage[0])
    full_val_out = {
        "parity_max_abs_logit_err": max_parity_err,
        "temperature": float(net.temperature.item()),
        "ce_all": ce_all,
        "ppl_all": math.exp(ce_all),
        "ce_by_stage": {str(s_id): float(ce_stage[s_id] / cnt_stage[s_id]) for s_id in (1, 2, 3, 4)},
        "ce_by_mode": {md: float(ce_mode[md] / cnt_mode[md]) for md in sorted(ce_mode)},
        "ce_by_pos_bin": {
            lbl: float(pos_ce[i] / pos_cnt[i])
            for i, lbl in enumerate(("pos_0", "pos_1_4", "pos_5_8", "pos_9_plus"))
        },
        "pos_bin_tokens": {
            lbl: int(pos_cnt[i]) for i, lbl in enumerate(("pos_0", "pos_1_4", "pos_5_8", "pos_9_plus"))
        },
    }
    return full_val_out, probe_results


# ---------------------------------------------------------------------------
# Pass 2: Detailed Mechanistic Audit on Common Stratified Sample
# ---------------------------------------------------------------------------

def _effective_rank_from_cov(sum_x: torch.Tensor, sum_xx: torch.Tensor, count: int) -> float:
    if count <= 1:
        return 0.0
    mean = sum_x / count
    cov = (sum_xx / count) - torch.outer(mean, mean)
    cov = 0.5 * (cov + cov.T)
    eigs = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    s1 = float(eigs.sum().item())
    s2 = float(eigs.square().sum().item())
    return (s1 * s1 / s2) if s2 > 1e-18 else 0.0


def _logit_stats(s):
    """Keep the historical scale proxy separate from matched within-query moments."""
    sc, sb = s[10] ** 2, s[11] ** 2
    return {
        "std_content_logits": float(s[10]),
        "std_bias_logits": float(s[11]),
        "content_scale_proxy": float(sc / (sc + sb)) if sc + sb > 1e-18 else 0.0,
        "var_content_logits": float(s[12]),
        "var_bias_logits": float(s[13]),
        "cov_content_bias_logits": float(s[14]),
        "var_combined_logits": float(s[12] + s[13] + 2 * s[14]),
    }


@torch.inference_mode()
def run_sample_mechanistic_audit(net, sample_batches) -> Dict[str, object]:
    n_layers = len(net.layers)
    n_heads = net.layers[0].heads
    dim = net.dim
    d_ff = net.layers[0].up.shape[1]

    exit_ce_sum = np.zeros((n_layers, 5), dtype=np.float64)
    exit_tok_cnt = np.zeros(5, dtype=np.int64)

    # Attention distance & BOS stats on pos >= 9 (all bins exist) and all pos >= 1
    attn_p9 = np.zeros((n_layers, n_heads, 15), dtype=np.float64)
    counts = _window_counts(sample_batches)
    distance_fields = ("mass_bos", "mass_d9_plus", "mass_d9_plus_non_bos", "mean_dist", "mean_dist_non_bos")
    distance_sums = {k: np.zeros((n_layers, len(distance_fields)), dtype=np.float64) for k in counts}
    p9_count = 0
    attn_p1 = np.zeros((n_layers, n_heads, 6), dtype=np.float64)
    p1_count = 0

    x_sum = torch.zeros((n_layers, dim), dtype=torch.float64)
    x_xx = torch.zeros((n_layers, dim, dim), dtype=torch.float64)
    att_sum = torch.zeros((n_layers, dim), dtype=torch.float64)
    att_xx = torch.zeros((n_layers, dim, dim), dtype=torch.float64)
    rep_tok_count = 0

    x_cos_sum = np.zeros(n_layers, dtype=np.float64)
    att_cos_sum = np.zeros(n_layers, dtype=np.float64)
    q_cos_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
    cos_seq_count = 0

    mlp_fires = torch.zeros((n_layers, d_ff), dtype=torch.int64)
    mlp_fire_by_stage = np.zeros((n_layers, 4), dtype=np.float64)
    z_minus_tau_by_stage = np.zeros((n_layers, 4), dtype=np.float64)
    z_mean_by_stage = [torch.zeros((n_layers, d_ff), dtype=torch.float64) for _ in range(4)]
    stage_tok_counts = np.zeros(4, dtype=np.int64)

    pos_arr = torch.arange(128)
    dist_full = (pos_arr[:, None] - pos_arr[None, :]).abs()

    for _, x, y, stages, _ in sample_batches:
        valid = y != IGNORE
        B, T = x.shape
        pos_idx = torch.arange(T)
        dist = dist_full[:T, :T]
        causal_valid = torch.tril(torch.ones((T, T), dtype=torch.bool), diagonal=-1)
        m_d1 = causal_valid & (dist == 1)
        m_d2_4 = causal_valid & (dist >= 2) & (dist <= 4)
        m_d5_8 = causal_valid & (dist >= 5) & (dist <= 8)
        m_d9p = causal_valid & (dist >= 9)
        bos_keys = (x == BOS)[:, None, None, :]

        states, details = encode_with_intervention(net, x, mode="clean", return_details=True)

        flat_y = y[valid]
        n_v = int(valid.sum().item())
        exit_tok_cnt[0] += n_v
        stage_grid = torch.from_numpy(stages)[:, None].expand(B, T)
        vs = stage_grid[valid].numpy()
        for s_id in (1, 2, 3, 4):
            c_s = int((vs == s_id).sum())
            exit_tok_cnt[s_id] += c_s
            stage_tok_counts[s_id - 1] += c_s

        for l_idx in range(n_layers):
            lg = net.logits(states[l_idx][valid])
            losses = F.cross_entropy(lg, flat_y, reduction="none").double().numpy()
            exit_ce_sum[l_idx, 0] += float(losses.sum())
            for s_id in (1, 2, 3, 4):
                sm = vs == s_id
                if sm.any():
                    exit_ce_sum[l_idx, s_id] += float(losses[sm].sum())

        vp1 = valid & (pos_idx.unsqueeze(0) >= 1)
        vp9 = valid & (pos_idx.unsqueeze(0) >= 9)
        initial = x[:, :1] == BOS
        p9_by_window = {"initial": vp9 & initial, "continuation": vp9 & ~initial}
        n_p1 = int(vp1.sum().item())
        n_p9 = int(vp9.sum().item())
        p1_count += n_p1
        p9_count += n_p9
        rep_tok_count += n_v

        eye_t = torch.eye(T, dtype=torch.bool).unsqueeze(0)
        pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1) & (~eye_t)
        pair_cnts = pair_mask.sum(dim=(1, 2))
        has_pairs = pair_cnts > 0
        cos_seq_count += int(has_pairs.sum().item())

        max_ent_pos = torch.log(pos_idx.clamp(min=1).double())
        dist_f = dist.double()
        key_cnt = pos_idx.clamp(min=1).double().view(1, 1, T)
        cm = causal_valid.double().view(1, 1, T, T)

        for l_idx in range(n_layers):
            det = details[l_idx]
            a = det["a"].double()
            cs = det["content_scores"].double()
            bs = det["bias_scores"].double()
            m_bool = net.layers[l_idx].mask[:T, :T] == 0
            a_bias = F.softmax(bs.masked_fill(m_bool, float("-inf")), dim=-1).unsqueeze(0)
            kl = (a.clamp(min=1e-12) * (a.clamp(min=1e-12).log() - a_bias.clamp(min=1e-12).log())).sum(dim=-1)
            ent = -(a.clamp(min=1e-12) * a.clamp(min=1e-12).log()).sum(dim=-1)

            d1_m = (a * m_d1).sum(dim=-1)
            d24_m = (a * m_d2_4).sum(dim=-1)
            d58_m = (a * m_d5_8).sum(dim=-1)
            d9p_m = (a * m_d9p).sum(dim=-1)
            bos_m = (a * bos_keys).sum(dim=-1)
            a_nb = a.masked_fill(bos_keys, 0.0)
            d9p_nb_m = (a_nb * m_d9p).sum(dim=-1)
            mean_d = (a * dist_f).sum(dim=-1)
            mean_d_nb = (a_nb * dist_f).sum(dim=-1) / a_nb.sum(dim=-1).clamp(min=1e-12)

            if n_p1 > 0:
                for hi in range(n_heads):
                    attn_p1[l_idx, hi, 0] += float(d1_m[:, hi][vp1].sum().item())
                    attn_p1[l_idx, hi, 1] += float(d24_m[:, hi][vp1].sum().item())
                    attn_p1[l_idx, hi, 2] += float(d58_m[:, hi][vp1].sum().item())
                    attn_p1[l_idx, hi, 3] += float(d9p_m[:, hi][vp1].sum().item())
                    attn_p1[l_idx, hi, 4] += float(bos_m[:, hi][vp1].sum().item())
                    attn_p1[l_idx, hi, 5] += float(kl[:, hi][vp1].sum().item())

            if n_p9 > 0:
                distances = torch.stack((bos_m, d9p_m, d9p_nb_m, mean_d, mean_d_nb), dim=-1).mean(dim=1)
                for kind, selected in p9_by_window.items():
                    distance_sums[kind][l_idx] += distances[selected].sum(dim=0).numpy()

                # Population moments over the same causal keys per head and query.
                cs_mean = (cs * cm).sum(dim=-1) / key_cnt
                cs_centered = (cs - cs_mean.unsqueeze(-1)) * cm
                cs_var = cs_centered.square().sum(dim=-1) / key_cnt
                cs_std = cs_var.sqrt()
                bs_e = bs.unsqueeze(0)
                bs_mean = (bs_e * cm).sum(dim=-1) / key_cnt
                bs_centered = (bs_e - bs_mean.unsqueeze(-1)) * cm
                bs_var = (bs_centered.square().sum(dim=-1) / key_cnt).expand(B, n_heads, T)
                bs_std = bs_var.sqrt()
                cov = (cs_centered * bs_centered).sum(dim=-1) / key_cnt
                max_e9 = max_ent_pos.unsqueeze(0).expand(B, T)[vp9]
                for hi in range(n_heads):
                    attn_p9[l_idx, hi, 0] += float(d1_m[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 1] += float(d24_m[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 2] += float(d58_m[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 3] += float(d9p_m[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 4] += float(bos_m[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 5] += float(d9p_nb_m[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 6] += float(mean_d[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 7] += float(mean_d_nb[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 8] += float((ent[:, hi][vp9] / max_e9).sum().item())
                    attn_p9[l_idx, hi, 9] += float(kl[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 10] += float(cs_std[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 11] += float(bs_std[:, hi][vp9].sum().item())
                    attn_p9[l_idx, hi, 12] += float(cs_var[:, hi][vp9].sum())
                    attn_p9[l_idx, hi, 13] += float(bs_var[:, hi][vp9].sum())
                    attn_p9[l_idx, hi, 14] += float(cov[:, hi][vp9].sum())

            xv = det["x_out"][valid].double()
            av = det["att_update"][valid].double()
            x_sum[l_idx] += xv.sum(dim=0)
            x_xx[l_idx] += xv.T @ xv
            att_sum[l_idx] += av.sum(dim=0)
            att_xx[l_idx] += av.T @ av

            if has_pairs.any():
                pm_f = pair_mask.float()
                pc_f = pair_cnts[has_pairs].float()
                xn = F.normalize(det["x_out"].float(), dim=-1)
                x_cos_sum[l_idx] += float(((torch.bmm(xn, xn.transpose(1, 2)) * pm_f).sum(dim=(1, 2))[has_pairs] / pc_f).sum().item())
                an = F.normalize(det["att_update"].float(), dim=-1)
                att_cos_sum[l_idx] += float(((torch.bmm(an, an.transpose(1, 2)) * pm_f).sum(dim=(1, 2))[has_pairs] / pc_f).sum().item())
                qh = det["q"].float()
                for hi in range(n_heads):
                    q_cos_sum[l_idx, hi] += float(((torch.bmm(qh[:, hi], qh[:, hi].transpose(1, 2)) * pm_f).sum(dim=(1, 2))[has_pairs] / pc_f).sum().item())

            hv = det["h"][valid]
            zv = det["z"][valid]
            fired = hv > 1e-6
            mlp_fires[l_idx] += fired.sum(dim=0)
            tau = net.layers[l_idx].threshold.detach()
            for s_id in (1, 2, 3, 4):
                sm = torch.from_numpy(vs == s_id)
                if sm.any():
                    mlp_fire_by_stage[l_idx, s_id - 1] += float(fired[sm].float().mean(dim=-1).sum().item())
                    z_mean_by_stage[s_id - 1][l_idx] += zv[sm].double().sum(dim=0)
                    z_minus_tau_by_stage[l_idx, s_id - 1] += float((zv[sm].double() - tau.double()).mean(dim=-1).sum().item())

    layers_out = []
    for l_idx in range(n_layers):
        layer = net.layers[l_idx]
        bias_raw = layer.bias.detach().double()
        heads_p9 = []
        for hi in range(n_heads):
            b_h = bias_raw[hi]
            s = attn_p9[l_idx, hi] / max(1, p9_count)
            heads_p9.append({
                "head": hi,
                "mass_d1": float(s[0]),
                "mass_d2_4": float(s[1]),
                "mass_d5_8": float(s[2]),
                "mass_d9_plus": float(s[3]),
                "mass_bos": float(s[4]),
                "mass_d9_plus_non_bos": float(s[5]),
                "mean_dist": float(s[6]),
                "mean_dist_non_bos": float(s[7]),
                "ent_norm": float(s[8]),
                "kl_to_bias_only": float(s[9]),
                **_logit_stats(s),
                "q_pairwise_cos": float(q_cos_sum[l_idx, hi] / max(1, cos_seq_count)),
                "bias_profile": {
                    "d1": float(b_h[1].item()),
                    "d2_4_mean": float(b_h[2:5].mean().item()),
                    "d5_8_mean": float(b_h[5:9].mean().item()),
                    "d9_32_mean": float(b_h[9:33].mean().item()),
                    "d33_127_mean": float(b_h[33:128].mean().item()),
                    "d1_minus_d9_32": float((b_h[1] - b_h[9:33].mean()).item()),
                },
            })

        s_mean = attn_p9[l_idx].mean(axis=0) / max(1, p9_count)
        s_all = attn_p1[l_idx].mean(axis=0) / max(1, p1_count)
        tau_np = layer.threshold.detach().double()
        stage_z_rmse = [
            float(((z_mean_by_stage[s_i][l_idx] / max(1, int(stage_tok_counts[s_i]))) - tau_np).square().mean().sqrt().item())
            for s_i in range(4)
        ]

        layers_out.append({
            "layer": l_idx + 1,
            "exit_ce_all": float(exit_ce_sum[l_idx, 0] / exit_tok_cnt[0]),
            "exit_ce_by_stage": {str(s_id): float(exit_ce_sum[l_idx, s_id] / exit_tok_cnt[s_id]) for s_id in (1, 2, 3, 4)},
            "attn_p9_mean": {
                "mass_d1": float(s_mean[0]),
                "mass_d2_4": float(s_mean[1]),
                "mass_d5_8": float(s_mean[2]),
                "mass_d9_plus": float(s_mean[3]),
                "mass_bos": float(s_mean[4]),
                "mass_d9_plus_non_bos": float(s_mean[5]),
                "mean_dist": float(s_mean[6]),
                "mean_dist_non_bos": float(s_mean[7]),
                "ent_norm": float(s_mean[8]),
                "kl_to_bias_only": float(s_mean[9]),
                **_logit_stats(s_mean),
            },
            "attn_p9_by_window": {
                kind: dict(zip(distance_fields, (distance_sums[kind][l_idx] / count["p9_targets"]).tolist()))
                for kind, count in counts.items() if count["p9_targets"]
            },
            "attn_all_p1_mean": {
                "mass_d1": float(s_all[0]),
                "mass_d2_4": float(s_all[1]),
                "mass_d5_8": float(s_all[2]),
                "mass_d9_plus": float(s_all[3]),
                "mass_bos": float(s_all[4]),
                "kl_to_bias_only": float(s_all[5]),
            },
            "heads_p9": heads_p9,
            "rep_health": {
                "x_pairwise_cos": float(x_cos_sum[l_idx] / max(1, cos_seq_count)),
                "att_update_pairwise_cos": float(att_cos_sum[l_idx] / max(1, cos_seq_count)),
                "x_eff_rank": _effective_rank_from_cov(x_sum[l_idx], x_xx[l_idx], rep_tok_count),
                "att_update_eff_rank": _effective_rank_from_cov(att_sum[l_idx], att_xx[l_idx], rep_tok_count),
            },
            "mlp_health": {
                "units": d_ff,
                "silent_units": int((mlp_fires[l_idx] == 0).sum().item()),
                "firing_rate_by_stage": {
                    str(s_id): float(mlp_fire_by_stage[l_idx, s_id - 1] / max(1, int(stage_tok_counts[s_id - 1])))
                    for s_id in (1, 2, 3, 4)
                },
                "z_minus_tau_mean_by_stage": {
                    str(s_id): float(z_minus_tau_by_stage[l_idx, s_id - 1] / max(1, int(stage_tok_counts[s_id - 1])))
                    for s_id in (1, 2, 3, 4)
                },
                "z_mean_vs_tau_rmse_by_stage": {str(s_id): stage_z_rmse[s_id - 1] for s_id in (1, 2, 3, 4)},
            },
        })

    return {
        "sample_targets": int(exit_tok_cnt[0]),
        "sample_p1_targets": int(p1_count),
        "sample_p9_targets": int(p9_count),
        "sample_final_ce": float(exit_ce_sum[-1, 0] / exit_tok_cnt[0]),
        "sample_final_ce_by_stage": {str(s_id): float(exit_ce_sum[-1, s_id] / exit_tok_cnt[s_id]) for s_id in (1, 2, 3, 4)},
        "layers": layers_out,
    }


# ---------------------------------------------------------------------------
# Pass 3: Counterfactual CE + Sample Prefix-Probe Gains (1 Shared Pass / Mode)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_sample_counterfactual(
    net,
    sample_batches,
    sample_gathers,
    *,
    mode: str,
    layer_subset: Optional[set] = None,
) -> Dict[str, object]:
    ce_stage = np.zeros(5, dtype=np.float64)
    cnt_stage = np.zeros(5, dtype=np.int64)
    ce_mode = defaultdict(float)
    cnt_mode = defaultdict(int)
    ce_window = defaultdict(float)
    cnt_window = defaultdict(int)
    ce_p9 = 0.0
    cnt_p9 = 0

    probe_bufs = {}
    for pname, (probe_obj, _) in sample_gathers.items():
        n = len(probe_obj.gold)
        probe_bufs[pname] = {
            "actual": np.full(n, np.nan, dtype=np.float64),
            "shuffled": np.full(n, np.nan, dtype=np.float64),
            "margin": np.full(n, np.nan, dtype=np.float64),
            "prediction": np.full(n, -1, dtype=np.int64),
        }

    for b_idx, (_, x, y, stages, modes) in enumerate(sample_batches):
        valid = y != IGNORE
        B, T = x.shape
        states, _ = encode_with_intervention(net, x, mode=mode, layer_subset=layer_subset, return_details=False)
        last_state = states[-1]
        lg = net.logits(last_state[valid])
        losses = F.cross_entropy(lg, y[valid], reduction="none").double().numpy()
        ce_stage[0] += float(losses.sum())
        cnt_stage[0] += int(losses.size)

        stage_grid = torch.from_numpy(stages)[:, None].expand(B, T)
        vs = stage_grid[valid].numpy()
        for s_id in (1, 2, 3, 4):
            sm = vs == s_id
            if sm.any():
                ce_stage[s_id] += float(losses[sm].sum())
                cnt_stage[s_id] += int(sm.sum())

        val_np = valid.numpy()
        loss_mat = np.zeros((B, T), dtype=np.float64)
        loss_mat[val_np] = losses
        for bi, md in enumerate(modes):
            bm = val_np[bi]
            ce_mode[md] += float(loss_mat[bi, bm].sum())
            cnt_mode[md] += int(bm.sum())
            kind = "initial" if x[bi, 0] == BOS else "continuation"
            ce_window[kind] += float(loss_mat[bi, bm].sum())
            cnt_window[kind] += int(bm.sum())
        if T > 9:
            m9 = val_np[:, 9:]
            if m9.any():
                ce_p9 += float(loss_mat[:, 9:][m9].sum())
                cnt_p9 += int(m9.sum())

        flat_state = last_state.flatten(0, 1)
        for pname, (probe_obj, gather_list) in sample_gathers.items():
            g_item = gather_list[b_idx]
            if g_item is None:
                continue
            flat_idx, tgt_idx = g_item
            scores = net.logits(flat_state.index_select(0, flat_idx))
            vals, ids = scores.topk(2, dim=-1)
            buf = probe_bufs[pname]
            buf["prediction"][tgt_idx] = ids[:, 0].numpy()
            buf["margin"][tgt_idx] = (vals[:, 0] - vals[:, 1]).numpy()
            y_pair = np.stack((probe_obj.gold[tgt_idx], probe_obj.gold[probe_obj.perm[tgt_idx]]), axis=1)
            nll = -scores.log_softmax(-1).gather(1, torch.from_numpy(y_pair))
            buf["actual"][tgt_idx], buf["shuffled"][tgt_idx] = nll.double().numpy().T

    sample_probe_gains = {}
    for pname, (probe_obj, _) in sample_gathers.items():
        buf = probe_bufs[pname]
        pm = probe_metrics(probe_obj, buf["actual"], buf["shuffled"], buf["prediction"], buf["margin"])
        sample_probe_gains[pname] = {
            "actual": pm["total"]["actual"],
            "permuted": pm["total"]["permuted"],
            "gain": pm["total"]["gain"],
        }

    return {
        "ce_all": float(ce_stage[0] / cnt_stage[0]),
        "ce_p9": float(ce_p9 / max(1, cnt_p9)),
        "ce_by_stage": {str(s_id): float(ce_stage[s_id] / cnt_stage[s_id]) for s_id in (1, 2, 3, 4)},
        "ce_by_mode": {md: float(ce_mode[md] / cnt_mode[md]) for md in sorted(ce_mode)},
        "ce_by_window": {k: ce_window[k] / n for k, n in cnt_window.items() if n},
        "sample_probes": sample_probe_gains,
    }


def compute_weight_comparison(net_grow, net_mix) -> Dict[str, object]:
    emb_cos = float(F.cosine_similarity(net_grow.embedding.detach().float(), net_mix.embedding.detach().float(), dim=-1).mean().item())
    read_cos = float(F.cosine_similarity(net_grow.read.detach().float().T, net_mix.read.detach().float().T, dim=-1).mean().item())
    bias_l1_by_layer = [float((lg.bias.detach() - lm.bias.detach()).abs().mean().item()) for lg, lm in zip(net_grow.layers, net_mix.layers)]
    return {
        "embedding_mean_row_cos": emb_cos,
        "read_mean_col_cos": read_cos,
        "bias_mean_abs_diff_by_layer": bias_l1_by_layer,
        "temp_grow": float(net_grow.temperature.item()),
        "temp_mix": float(net_mix.temperature.item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only mechanistic audit of frozen positive_lab checkpoints.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="New results file. Existing files are protected.")
    parser.add_argument("--sample-per-stage", type=int, default=DEFAULT_SAMPLE_PER_STAGE)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--models", type=str, nargs="+", default=[f"{t}:{k}" for t, k in MODEL_SPECS])
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out path.")
    if args.sample_per_stage < 1:
        parser.error("--sample-per-stage must be positive")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t_start = time.perf_counter()

    print(
        f"CPU threads: intra={torch.get_num_threads()}, interop={torch.get_num_interop_threads()} | "
        f"torch={torch.__version__}, numpy={np.__version__}",
        flush=True,
    )

    full_batches, sample_batches, full_gathers, sample_gathers, data_meta = load_validation_data(
        sample_per_stage=args.sample_per_stage
    )
    print(
        f"Loaded val_1..val_4: full={data_meta['full_validation']['total_records']} rec "
        f"({data_meta['full_validation']['total_targets']} tok), "
        f"stratified sample={data_meta['common_stratified_sample']['total_records']} rec "
        f"({data_meta['common_stratified_sample']['total_targets']} tok) | all null controls = 0.0",
        flush=True,
    )

    interventions: List[Tuple[str, str, Optional[set]]] = [
        ("clean", "clean", None),
        ("noop_mask", "noop_mask", None),
        ("zero_content", "zero_content", None),
        ("zero_bias", "zero_bias", None),
        ("no_attention", "no_attention", None),
        ("no_attention_early_1_4", "no_attention", {0, 1, 2, 3}),
        ("no_attention_late_5_8", "no_attention", {4, 5, 6, 7}),
        ("no_mlp", "no_mlp", None),
        ("no_bos", "no_bos", None),
        ("avg_earlier_ge5", "avg_earlier_ge5", None),
        ("horizon_d1", "horizon_d1", None),
        ("horizon_d4", "horizon_d4", None),
        ("horizon_d4_plus_bos", "horizon_d4_plus_bos", None),
        ("horizon_d8", "horizon_d8", None),
    ]

    specs = [tuple(item.split(":")) for item in args.models]
    records = []
    loaded_for_pairing: Dict[Tuple[str, str, int], torch.nn.Module] = {}

    for tag, kind in specs:
        for seed in args.seeds:
            t0 = time.perf_counter()
            net, ck, digest = load_checkpoint(tag, kind, seed)
            if (tag, kind) in (("growing64", "C"), ("mixed64", "C"), ("growing64", "signed"), ("mixed64", "signed")):
                loaded_for_pairing[(tag, kind, seed)] = net

            # 1. Full val CE + exact last-1, last-4, last-8 prefix probes in ONE pass
            full_val, full_probes = run_full_val_and_probes(net, full_batches, full_gathers)

            # Verify exact parity against frozen context_check & long_context for growing64!
            if tag == "growing64" and kind in ("C", "signed"):
                cc_path = RUNS / "context_check" / f"{kind}_{seed}_s4.json"
                if cc_path.is_file():
                    cc = json.loads(cc_path.read_text(encoding="utf-8"))
                    assert abs(full_probes["last1"]["total"]["gain"] - cc["total"]["gain"]) < 1e-4, (
                        f"context_check mismatch: {full_probes['last1']['total']['gain']} vs {cc['total']['gain']}"
                    )
                lc_path = RUNS / "long_context" / f"{kind}_{seed}_s4.json"
                if lc_path.is_file():
                    lc = json.loads(lc_path.read_text(encoding="utf-8"))
                    assert abs(full_probes["last4"]["total"]["gain"] - lc["suffix"]["4"]["total"]["gain"]) < 1e-4
                    assert abs(full_probes["last8"]["total"]["gain"] - lc["suffix"]["8"]["total"]["gain"]) < 1e-4

            # 2. Detailed mechanistic audit on the stratified sample
            sample_mech = run_sample_mechanistic_audit(net, sample_batches)

            # 3. Counterfactuals and controls on the same sample
            cf_raw = {}
            for cf_name, cf_mode, l_sub in interventions:
                cf_raw[cf_name] = run_sample_counterfactual(net, sample_batches, sample_gathers, mode=cf_mode, layer_subset=l_sub)

            base_s = cf_raw["clean"]
            assert abs(cf_raw["noop_mask"]["ce_all"] - base_s["ce_all"]) < 1e-6, "noop_mask control failed!"
            assert abs(base_s["ce_all"] - sample_mech["sample_final_ce"]) < 1e-5, "sample clean CE mismatch!"

            cf_results = {}
            for cf_name, res in cf_raw.items():
                cf_results[cf_name] = {
                    **res,
                    "delta_ce_all": res["ce_all"] - base_s["ce_all"],
                    "delta_ce_p9": res["ce_p9"] - base_s["ce_p9"],
                    "delta_ce_by_stage": {
                        s_k: res["ce_by_stage"][s_k] - base_s["ce_by_stage"][s_k] for s_k in ("1", "2", "3", "4")
                    },
                    "delta_ce_by_mode": {
                        md: res["ce_by_mode"][md] - base_s["ce_by_mode"][md] for md in res["ce_by_mode"]
                    },
                    "delta_ce_by_window": {
                        k: ce - base_s["ce_by_window"][k] for k, ce in res["ce_by_window"].items()
                    },
                    "delta_sample_gain_last1": res["sample_probes"]["last1"]["gain"] - base_s["sample_probes"]["last1"]["gain"],
                    "delta_sample_gain_last4": res["sample_probes"]["last4"]["gain"] - base_s["sample_probes"]["last4"]["gain"],
                }

            elapsed = time.perf_counter() - t0
            rec = {
                "tag": tag,
                "kind": kind,
                "seed": seed,
                "stage": ck["stage"],
                "depth": ck["depth"],
                "width": ck["width"],
                "checkpoint_sha256": digest,
                "elapsed_sec": elapsed,
                "full_val": full_val,
                "full_prefix_probes": full_probes,
                "sample_mechanistic": sample_mech,
                "sample_counterfactuals": cf_results,
            }
            records.append(rec)

            l_d1 = float(np.mean([ly["attn_p9_mean"]["mass_d1"] for ly in sample_mech["layers"]]))
            l_d9nb = float(np.mean([ly["attn_p9_mean"]["mass_d9_plus_non_bos"] for ly in sample_mech["layers"]]))
            l_bos = float(np.mean([ly["attn_p9_mean"]["mass_bos"] for ly in sample_mech["layers"]]))
            l_cs = float(np.mean([ly["attn_p9_mean"]["content_scale_proxy"] for ly in sample_mech["layers"]]))
            print(
                f"[{tag:9s}/{kind:6s}/s{seed}] "
                f"fullCE={full_val['ce_all']:.4f} (ppl={full_val['ppl_all']:.2f}) | "
                f"gain(1/4/8)={full_probes['last1']['total']['gain']:.3f}/"
                f"{full_probes['last4']['total']['gain']:.4f}/"
                f"{full_probes['last8']['total']['gain']:.4f} | "
                f"attn(d1/d9nb/bos)={l_d1:.2f}/{l_d9nb:.2f}/{l_bos:.2f} content_scale_proxy={l_cs:.2f} | "
                f"dCE(0c/0b/avg5/h4/nb)={cf_results['zero_content']['delta_ce_all']:+.3f}/"
                f"{cf_results['zero_bias']['delta_ce_all']:+.3f}/"
                f"{cf_results['avg_earlier_ge5']['delta_ce_all']:+.3f}/"
                f"{cf_results['horizon_d4']['delta_ce_all']:+.3f}/"
                f"{cf_results['no_bos']['delta_ce_all']:+.3f} | {elapsed:.1f}s",
                flush=True,
            )

    # Paired growing64 vs mixed64 comparisons (same seeds 101, 202, 303)
    paired_deltas = {}
    for kind in ("C", "signed"):
        pair_rows = []
        for seed in args.seeds:
            g_rec = next((r for r in records if (r["tag"], r["kind"], r["seed"]) == ("growing64", kind, seed)), None)
            m_rec = next((r for r in records if (r["tag"], r["kind"], r["seed"]) == ("mixed64", kind, seed)), None)
            if g_rec is None or m_rec is None:
                continue
            w_cmp = compute_weight_comparison(
                loaded_for_pairing[("growing64", kind, seed)],
                loaded_for_pairing[("mixed64", kind, seed)],
            )
            pair_rows.append({
                "seed": seed,
                "delta_full_ce_all": m_rec["full_val"]["ce_all"] - g_rec["full_val"]["ce_all"],
                "delta_full_ce_by_stage": {
                    s_k: m_rec["full_val"]["ce_by_stage"][s_k] - g_rec["full_val"]["ce_by_stage"][s_k] for s_k in ("1", "2", "3", "4")
                },
                "delta_full_ce_by_mode": {
                    md: m_rec["full_val"]["ce_by_mode"][md] - g_rec["full_val"]["ce_by_mode"][md]
                    for md in g_rec["full_val"]["ce_by_mode"]
                },
                "delta_gain_last1": m_rec["full_prefix_probes"]["last1"]["total"]["gain"] - g_rec["full_prefix_probes"]["last1"]["total"]["gain"],
                "delta_gain_last4": m_rec["full_prefix_probes"]["last4"]["total"]["gain"] - g_rec["full_prefix_probes"]["last4"]["total"]["gain"],
                "delta_gain_last8": m_rec["full_prefix_probes"]["last8"]["total"]["gain"] - g_rec["full_prefix_probes"]["last8"]["total"]["gain"],
                "delta_gain_last1_by_stage": {
                    s_k: (
                        m_rec["full_prefix_probes"]["last1"]["by_lesson"][s_k]["gain"]
                        - g_rec["full_prefix_probes"]["last1"]["by_lesson"][s_k]["gain"]
                    )
                    for s_k in ("1", "2", "3", "4")
                },
                "delta_cf_zero_content": m_rec["sample_counterfactuals"]["zero_content"]["delta_ce_all"] - g_rec["sample_counterfactuals"]["zero_content"]["delta_ce_all"],
                "delta_cf_avg_earlier_ge5": m_rec["sample_counterfactuals"]["avg_earlier_ge5"]["delta_ce_all"] - g_rec["sample_counterfactuals"]["avg_earlier_ge5"]["delta_ce_all"],
                "delta_cf_horizon_d4": m_rec["sample_counterfactuals"]["horizon_d4"]["delta_ce_all"] - g_rec["sample_counterfactuals"]["horizon_d4"]["delta_ce_all"],
                "weights": w_cmp,
            })
        if pair_rows:
            paired_deltas[kind] = {
                "by_seed": pair_rows,
                "mean_delta_full_ce_all": float(np.mean([p["delta_full_ce_all"] for p in pair_rows])),
                "mean_delta_full_ce_by_stage": {
                    s_k: float(np.mean([p["delta_full_ce_by_stage"][s_k] for p in pair_rows])) for s_k in ("1", "2", "3", "4")
                },
                "mean_delta_gain_last1": float(np.mean([p["delta_gain_last1"] for p in pair_rows])),
                "mean_delta_gain_last4": float(np.mean([p["delta_gain_last4"] for p in pair_rows])),
                "mean_delta_gain_last8": float(np.mean([p["delta_gain_last8"] for p in pair_rows])),
            }

    # Group aggregates across seeds
    group_summary = {}
    for tag, kind in specs:
        key = f"{tag}:{kind}"
        grp = [r for r in records if (r["tag"], r["kind"]) == (tag, kind)]
        if not grp:
            continue

        def _mean(fn):
            return float(np.mean([fn(r) for r in grp]))

        def _std(fn):
            return float(np.std([fn(r) for r in grp]))

        per_layer_mean = []
        for l_idx in range(8):
            per_layer_mean.append({
                "layer": l_idx + 1,
                "exit_ce_all": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["exit_ce_all"]),
                "mass_d1": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["mass_d1"]),
                "mass_d2_4": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["mass_d2_4"]),
                "mass_d5_8": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["mass_d5_8"]),
                "mass_d9_plus": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["mass_d9_plus"]),
                "mass_bos": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["mass_bos"]),
                "mass_d9_plus_non_bos": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["mass_d9_plus_non_bos"]),
                "mean_dist": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["mean_dist"]),
                "mean_dist_non_bos": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["mean_dist_non_bos"]),
                "ent_norm": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["ent_norm"]),
                "kl_to_bias_only": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["kl_to_bias_only"]),
                "std_content_logits": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["std_content_logits"]),
                "std_bias_logits": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"]["std_bias_logits"]),
                **{
                    field: _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["attn_p9_mean"][field])
                    for field in ("content_scale_proxy", "var_content_logits", "var_bias_logits",
                                  "cov_content_bias_logits", "var_combined_logits")
                },
                "x_pairwise_cos": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["rep_health"]["x_pairwise_cos"]),
                "att_update_pairwise_cos": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["rep_health"]["att_update_pairwise_cos"]),
                "x_eff_rank": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["rep_health"]["x_eff_rank"]),
                "att_update_eff_rank": _mean(lambda r: r["sample_mechanistic"]["layers"][l_idx]["rep_health"]["att_update_eff_rank"]),
            })

        group_summary[key] = {
            "seeds": [r["seed"] for r in grp],
            "full_ce_all_mean": _mean(lambda r: r["full_val"]["ce_all"]),
            "full_ce_all_std": _std(lambda r: r["full_val"]["ce_all"]),
            "full_ppl_all_mean": _mean(lambda r: r["full_val"]["ppl_all"]),
            "full_ce_by_stage_mean": {
                s_k: _mean(lambda r: r["full_val"]["ce_by_stage"][s_k]) for s_k in ("1", "2", "3", "4")
            },
            "full_ce_by_mode_mean": {
                md: _mean(lambda r: r["full_val"]["ce_by_mode"][md]) for md in grp[0]["full_val"]["ce_by_mode"]
            },
            "full_gain_last1_mean": _mean(lambda r: r["full_prefix_probes"]["last1"]["total"]["gain"]),
            "full_gain_last4_mean": _mean(lambda r: r["full_prefix_probes"]["last4"]["total"]["gain"]),
            "full_gain_last8_mean": _mean(lambda r: r["full_prefix_probes"]["last8"]["total"]["gain"]),
            "full_gain_last1_by_stage_mean": {
                s_k: _mean(lambda r: r["full_prefix_probes"]["last1"]["by_lesson"][s_k]["gain"]) for s_k in ("1", "2", "3", "4")
            },
            "sample_cf_delta_ce_mean": {
                cf_name: _mean(lambda r, c=cf_name: r["sample_counterfactuals"][c]["delta_ce_all"])
                for cf_name, _, _ in interventions
            },
            "sample_cf_delta_ce_p9_mean": {
                cf_name: _mean(lambda r, c=cf_name: r["sample_counterfactuals"][c]["delta_ce_p9"])
                for cf_name, _, _ in interventions
            },
            "sample_cf_probe_last1_gain_mean": {
                cf_name: _mean(lambda r, c=cf_name: r["sample_counterfactuals"][c]["sample_probes"]["last1"]["gain"])
                for cf_name, _, _ in interventions
            },
            "sample_cf_probe_last4_gain_mean": {
                cf_name: _mean(lambda r, c=cf_name: r["sample_counterfactuals"][c]["sample_probes"]["last4"]["gain"])
                for cf_name, _, _ in interventions
            },
            "per_layer_mean": per_layer_mean,
        }

    payload = {
        "meta": {
            "script": str(Path(__file__).resolve().relative_to(EXP_ROOT)),
            "bos_protocol": "Token ID matches BOS. no_bos preserves the sole legal key at positions 0 and 1.",
            "bos_token_id": BOS,
            "content_scale_proxy": (
                "Legacy content_var_share. Squared mean content SD divided by the sum of squared mean SDs. "
                "This scale comparison ignores covariance and cannot measure variance explained."
            ),
            "logit_moments": (
                "Population variances and covariance over the same causal keys, averaged over scored "
                "queries at positions >=9. Combined variance includes twice the covariance."
            ),
            "script_sha256": _sha256(Path(__file__).resolve()),
            "torch_version": str(torch.__version__),
            "numpy_version": str(np.__version__),
            "torch_num_threads": int(torch.get_num_threads()),
            "torch_num_interop_threads": int(torch.get_num_interop_threads()),
            "total_wall_sec": time.perf_counter() - t_start,
            "model_specs": [f"{t}:{k}" for t, k in specs],
            "seeds": list(args.seeds),
            "sample_per_stage": args.sample_per_stage,
        },
        "data_audit": data_meta,
        "group_summary": group_summary,
        "paired_growing_vs_mixed": paired_deltas,
        "checkpoints": records,
    }

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with out_path.open("x", encoding="utf-8") as stream:
        stream.write(report)
    print(f"\nSaved complete audit to {out_path} ({payload['meta']['total_wall_sec']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
