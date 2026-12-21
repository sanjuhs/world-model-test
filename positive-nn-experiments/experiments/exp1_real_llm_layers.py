"""Experiment 1: Real 3B LLM Layer-by-Layer Understanding, Low-Rank Tuned Lens, Cognitive Core
(Facts vs. Fact-Free Logic), and Neuron Selectivity / Capability Gating Probe.

Fixes incorporated from Codex code review:
- Per-layer gradient accumulation inside train_tuned_lens() (eliminating T4 15GB OOM risk!).
- Low-rank residual Tuned Lens translators (rank=128) + held-out KL validation check.
- Fixes Qwen double-RMSNorm bug: final layer uses `out.logits` directly (asserting KL ~ 0)
  and skips final-layer translation.
- Exact complete multi-token answer scoring (sequence probability + greedy full-answer match)
  instead of single-token prefix scoring that could reward whitespace or partial digits.
- Explicitly labels intermediate generation as `simulated_early_exit` (full-backbone readout
  via Tuned Lens, no wall-clock speedup claimed).
- Safe native BF16 capability check (`capability[0] >= 8`), defaulting cleanly to FP16 on T4.
"""

from __future__ import annotations

import gc
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PROMPT_TIERS: Dict[str, List[Tuple[str, List[str]]]] = {
    "tier1_alphabets": [
        ("The next letter in the alphabet after A, B, C, D is", ["E"]),
        ("The next letter in the alphabet after J, K, L, M is", ["N"]),
        ("The next letter in the alphabet after P, Q, R, S is", ["T"]),
        ("Counting by twos: 2, 4, 6, 8,", ["10"]),
        ("Counting by fives: 5, 10, 15, 20,", ["25"]),
    ],
    "tier2_arithmetic": [
        ("Calculate: 7 + 5 =", ["12"]),
        ("Calculate: 15 - 6 =", ["9"]),
        ("Calculate: 6 * 4 =", ["24"]),
        ("Calculate: 9 + 8 =", ["17"]),
        ("Calculate: 20 / 4 =", ["5"]),
    ],
    "tier3_syntax": [
        ("The dogs in the park are running, and the dog in the yard", ["is"]),
        ("She went to the library yesterday to borrow a", ["book"]),
        ("The cat chased the mouse across the wooden", ["floor", "table", "deck", "porch"]),
        ("If it rains tomorrow, we will stay inside and", ["watch", "play", "read", "relax", "wait"]),
        ("He picked up the umbrella because it was starting to", ["rain"]),
    ],
    "tier4_memorized_facts": [
        ("The capital city of France is", ["Paris"]),
        ("The capital city of Japan is", ["Tokyo"]),
        ("The chemical symbol for gold is", ["Au"]),
        ("The largest planet in our solar system is", ["Jupiter"]),
        ("Water boils at sea level at 100 degrees", ["Celsius", "C"]),
    ],
    "tier5_fact_free_logic": [
        ("Zorx is taller than Blip. Blip is taller than Quaz. The tallest one is", ["Zorx"]),
        ("Zorx is taller than Blip. Blip is taller than Quaz. The shortest one is", ["Quaz"]),
        ("Mavo is heavier than Krin. Teld is heavier than Mavo. The heaviest one is", ["Teld"]),
        ("Given mapping: alpha -> pexa, beta -> sorn, gamma -> dulo. The value of beta is", ["sorn"]),
        ("Rule: replace every X with K. Input: X. Output:", ["K"]),
    ],
    "tier6_drone_engineering": [
        ("In a standard quadcopter, two opposite propellers spin clockwise and the other two spin", ["counterclockwise", "counter-clockwise"]),
        ("A brushless drone motor KV rating measures revolutions per minute per", ["volt"]),
        ("A PID flight controller uses proportional, integral, and", ["derivative"]),
        ("Electronic speed controllers convert direct current battery power to three-phase power for brushless", ["motors"]),
        ("To hold steady altitude indoors, small survey drones often pair a barometer with optical", ["flow"]),
    ],
}

SELECTIVITY_CORPUS: Dict[str, List[str]] = {
    "memorized_facts": [
        "The capital of France is Paris and the Eiffel Tower stands beside the Seine river.",
        "The chemical symbol for gold is Au and its atomic number is seventy-nine.",
        "Jupiter is the largest planet in our solar system and has a giant red storm.",
        "William Shakespeare wrote Hamlet, Macbeth, and Othello in early modern England.",
        "The Nile river flows northward through northeastern Africa into the Mediterranean Sea.",
        "Mount Everest rises above eight thousand eight hundred meters in the Himalayas.",
    ],
    "fact_free_logic": [
        "Zorx is heavier than Blip, and Blip is heavier than Quaz, so Zorx is heavier than Quaz.",
        "Krin precedes Mavo, and Mavo precedes Teld, therefore Teld comes last in the sequence.",
        "If alpha maps to pexa and beta maps to sorn, then querying beta must return sorn.",
        "Whenever bula is true, dexo becomes false; since bula is true, dexo is definitely false.",
        "Every fima contains two glors, and every glor contains three havis, so one fima has six havis.",
        "Given the pair (luma, orva), swapping the elements produces (orva, luma) regardless of meaning.",
    ],
    "drone_engineering": [
        "Quadcopter frames pair two clockwise and two counterclockwise propellers to cancel net yaw torque.",
        "Electronic speed controllers drive three-phase brushless motors whose RPM scales with KV and LiPo voltage.",
        "Tuning PID proportional, integral, and derivative gains eliminates roll and pitch oscillations in wind.",
        "MAVLink telemetry streams attitude quaternions, GPS lock, and 4S battery cell voltage to the ground station.",
        "Complementary IMU sensor fusion combines gyroscope angular rates with accelerometer gravity estimates.",
        "Lowering propeller pitch while increasing blade diameter boosts hover endurance for aerial survey multirotors.",
    ],
    "general_control": [
        "Browning proteins and sugars above 140 degrees Celsius triggers the savory Maillard reaction in cooking.",
        "Egg yolk lecithin emulsifies olive oil and lemon juice into a smooth and stable kitchen sauce.",
        "Kepler's third law relates a planet's orbital period squared to the cube of its semi-major axis.",
        "Space telescopes at the L2 Lagrange point observe faint infrared galaxies far from Earth's heat.",
        "Maya walked her little brown dog past the bakery while warm autumn leaves drifted down the street.",
        "The afternoon rain tapped quietly against the window as Sam finished reading his favorite adventure book.",
    ],
}

DRONE_HELD_OUT = [
    "Counter-rotating rotor pairs balance aerodynamic torque so a multirotor maintains steady yaw heading.",
    "PID derivative damping suppresses sudden roll overshoot when gusts strike a carbon fiber quadcopter arm.",
    "A 4S LiPo pack powers four ESC modules regulating three-phase brushless motor speed during hover.",
    "Barometer altitude hold and optical flow telemetry keep small survey quadcopters level indoors.",
    "Increasing rear motor thrust while lowering front motor thrust tilts the quadcopter forward smoothly.",
    "Soft vibration damping mounts protect the flight controller gyroscope from high-frequency rotor harmonics.",
]

GENERAL_HELD_OUT = [
    "Slowly simmering tough beef cuts breaks collagen into rich gelatin for tender winter stews.",
    "Transit photometry detects distant exoplanets by measuring periodic dips in a star's light curve.",
    "Every morning Leo watered the tomato seedlings in the backyard and watched bees visit the blossoms.",
    "Tempering dark chocolate carefully aligns cocoa butter crystals so the finished bar has a crisp snap.",
    "Comets move fastest near perihelion because solar gravitational pull peaks at closest approach.",
    "Blanching green beans in salted boiling water then shocking in ice water keeps them bright green.",
]

SIMULATED_EARLY_EXIT_PROMPTS = [
    ("alphabet", "The next five letters after A, B, C, D are"),
    ("fact", "The capital of France is"),
    ("fact_free_logic", "Zorx is taller than Blip. Blip is taller than Quaz. Therefore, the shortest one is"),
    ("nuanced", "Explain in one simple sentence why ice floats on liquid water:"),
]

TUNED_LENS_CALIB_FALLBACK = [
    "Machine learning models build hierarchical representations across layers, moving from simple token statistics to abstract reasoning.",
    "The quick brown fox jumps over the lazy dog while clouds drift across the bright blue afternoon sky.",
    "In mathematics, prime numbers greater than two are always odd, and every integer factors uniquely into primes.",
    "When water cools below zero degrees Celsius at standard pressure, hydrogen bonds arrange molecules into a crystal lattice.",
    "Electric motors convert electrical energy into mechanical rotation through magnetic fields acting on current-carrying coils.",
    "Scientists test hypotheses by running controlled experiments, measuring outcomes carefully, and comparing against strong baselines.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using energy absorbed from sunlight.",
    "A well-structured computer program separates data loading, model architecture, training loops, and evaluation cleanly.",
    "Rivers carve wide valleys over millennia as flowing currents carry fine sediment downstream toward coastal deltas.",
    "Careful measurement separates systematic bias from random noise across repeated laboratory observations.",
]


class LowRankTranslator(nn.Module):
    """Low-rank residual affine translator: h' = h + up(down(h)) + bias, initialized at identity."""

    def __init__(self, d_model: int, rank: int = 128):
        super().__init__()
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=True)
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(self.down(h))


class TunedLens(nn.Module):
    """Per-layer low-rank residual translators for intermediate layers 0..n_layers-2.

    Layer n_layers-1 (final layer) is NOT translated or re-normalized because HF causal LM
    backbones (Qwen2, Llama, Mistral) already apply final RMSNorm to hidden_states[-1].
    """

    def __init__(self, n_layers: int, d_model: int, rank: int = 128):
        super().__init__()
        self.n_layers = n_layers
        self.translators = nn.ModuleList(
            [LowRankTranslator(d_model, rank=rank) for _ in range(max(0, n_layers - 1))]
        )

    def forward(self, h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if layer_idx >= self.n_layers - 1:
            return h
        return self.translators[layer_idx](h)


def _get_transformer_backbone(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers, model.model.norm, model.lm_head
    raise ValueError(f"Unsupported model backbone structure: {type(model)}")


def _project_intermediate(hidden: torch.Tensor, norm: nn.Module, lm_head: nn.Module) -> torch.Tensor:
    """Project an UN-normalized intermediate residual state through final_norm + lm_head."""
    return lm_head(norm(hidden))


def _normalize_answer_str(text: str) -> str:
    cleaned = text.strip()
    m = re.match(r"([A-Za-z0-9\-]+)", cleaned)
    return (m.group(1) if m else cleaned).lower()


def _candidate_token_seqs(tokenizer, candidates: List[str]) -> List[List[int]]:
    """Build complete non-whitespace token ID sequences for every valid answer string."""
    seqs: List[List[int]] = []
    seen = set()
    for cand in candidates:
        for variant in (f" {cand}", cand):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            # Filter out bare whitespace prefixes that would reward predicting only a space
            if ids and tokenizer.decode([ids[0]]).strip() != "":
                key = tuple(ids)
                if key not in seen:
                    seen.add(key)
                    seqs.append(ids)
            elif len(ids) >= 2:
                # If tokenizer emits separate space token then answer token(s), keep the full sequence
                key = tuple(ids)
                if key not in seen:
                    seen.add(key)
                    seqs.append(ids)
    return seqs


def train_tuned_lens(
    model,
    tokenizer,
    device: torch.device,
    n_calib_texts: int = 64,
    max_len: int = 64,
    steps: int = 80,
    lr: float = 3e-3,
    rank: int = 128,
) -> Tuple[TunedLens, Dict[str, float]]:
    """Memory-safe calibration of low-rank Tuned Lens probes with per-layer backward()
    (avoids accumulating 36 computation graphs at once -> fits comfortably on T4 15GB!).
    """
    layers, final_norm, lm_head = _get_transformer_backbone(model)
    n_layers = len(layers)
    n_inter = n_layers - 1  # Exclude final layer (already normalized!)
    d_model = model.config.hidden_size
    model_dtype = next(model.parameters()).dtype

    calib_texts: List[str] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
        seen_txt = set()
        for row in ds:
            txt = row["text"].strip()
            if len(txt) > 80 and not txt.startswith("=") and txt not in seen_txt:
                seen_txt.add(txt)
                calib_texts.append(txt)
            if len(calib_texts) >= n_calib_texts:
                break
    except Exception:
        pass

    # Split UNIQUE documents into disjoint train/val sets BEFORE any repetition or token extraction!
    if len(calib_texts) >= 20:
        n_val_docs = max(4, int(0.2 * len(calib_texts)))
        train_docs = calib_texts[:-n_val_docs]
        val_docs = calib_texts[-n_val_docs:]
    else:
        unique_fb = list(dict.fromkeys(TUNED_LENS_CALIB_FALLBACK))
        n_val_docs = max(2, len(unique_fb) // 5)
        train_docs = unique_fb[:-n_val_docs]
        val_docs = unique_fb[-n_val_docs:]
    assert set(train_docs).isdisjoint(set(val_docs)), "Tuned Lens calibration doc overlap!"

    def _extract_hidden_and_probs(doc_list: List[str]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        c_h: List[List[torch.Tensor]] = [[] for _ in range(n_inter)]
        c_p: List[torch.Tensor] = []
        with torch.no_grad():
            for i in range(0, len(doc_list), 8):
                batch_txt = doc_list[i : i + 8]
                enc = tokenizer(
                    batch_txt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                ).to(device)
                out = model(**enc, output_hidden_states=True, use_cache=False)
                mask = enc["attention_mask"].bool()
                final_logits = out.logits.float()[mask]
                n_tok = final_logits.size(0)
                step_stride = max(1, n_tok // 64)
                idx_sel = torch.arange(0, n_tok, step_stride, device=device)
                c_p.append(F.softmax(final_logits[idx_sel], dim=-1).cpu())
                for l_idx in range(n_inter):
                    c_h[l_idx].append(out.hidden_states[l_idx + 1][mask][idx_sel].float().cpu())
        return [torch.cat(c_h[l_idx], dim=0) for l_idx in range(n_inter)], torch.cat(c_p, dim=0)

    model.eval()
    train_h, train_probs = _extract_hidden_and_probs(train_docs)
    val_h, val_probs = _extract_hidden_and_probs(val_docs)
    n_train = train_probs.size(0)
    n_val = val_probs.size(0)

    tuned_lens = TunedLens(n_layers=n_layers, d_model=d_model, rank=rank).to(device)
    optimizer = torch.optim.AdamW(tuned_lens.parameters(), lr=lr, weight_decay=1e-2)

    for p in model.parameters():
        p.requires_grad_(False)

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    batch_size = min(32 if vram_gb < 20.0 else 64, n_train)

    tuned_lens.train()
    for _ in range(steps):
        perm = torch.randperm(n_train)[:batch_size]
        p_target = train_probs[perm].to(device)
        optimizer.zero_grad()

        # Crucial T4 OOM fix: backprop one layer at a time so only ONE (B, V) graph exists in VRAM!
        for l_idx in range(n_inter):
            h_in = train_h[l_idx][perm].to(device)
            h_trans = tuned_lens(h_in, l_idx).to(model_dtype)
            logits_l = _project_intermediate(h_trans, final_norm, lm_head).float()
            log_p_l = F.log_softmax(logits_l, dim=-1)
            kl = F.kl_div(log_p_l, p_target, reduction="batchmean")
            (kl / n_inter).backward()
            del h_in, h_trans, logits_l, log_p_l, kl

        optimizer.step()

    # Evaluate held-out KL before vs. after Tuned Lens (raw vs. tuned)
    tuned_lens.eval()
    raw_val_kls, tuned_val_kls = [], []
    with torch.no_grad():
        p_val = val_probs[: min(64, val_probs.size(0))].to(device)
        nv = p_val.size(0)
        for l_idx in range(n_inter):
            h_v = val_h[l_idx][:nv].to(device)
            raw_lp = F.log_softmax(_project_intermediate(h_v.to(model_dtype), final_norm, lm_head).float(), dim=-1)
            tuned_lp = F.log_softmax(
                _project_intermediate(tuned_lens(h_v, l_idx).to(model_dtype), final_norm, lm_head).float(),
                dim=-1,
            )
            raw_val_kls.append(float(F.kl_div(raw_lp, p_val, reduction="batchmean").item()))
            tuned_val_kls.append(float(F.kl_div(tuned_lp, p_val, reduction="batchmean").item()))

    calib_stats = {
        "n_train_tokens": float(n_train),
        "n_val_tokens": float(n_val),
        "mean_raw_val_kl": float(np.mean(raw_val_kls)),
        "mean_tuned_val_kl": float(np.mean(tuned_val_kls)),
    }
    print(
        f"[Exp 1] Tuned Lens held-out KL: raw={calib_stats['mean_raw_val_kl']:.3f} -> "
        f"tuned={calib_stats['mean_tuned_val_kl']:.3f}"
    )
    return tuned_lens, calib_stats


@torch.no_grad()
def _score_complete_answer_at_layer(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    cand_seqs: List[List[int]],
    cand_teacher_outs: List[Optional[object]],
    layer_idx: int,
    n_layers: int,
    final_norm: nn.Module,
    lm_head: nn.Module,
    tuned_lens: Optional[TunedLens],
    model_dtype: torch.dtype,
    cached_prompt_logits: torch.Tensor,
) -> Tuple[float, int, str]:
    """Compute complete multi-token answer probability (reusing precomputed teacher-forced passes)
    and exact full-answer greedy match at `layer_idx`.
    """
    total_seq_prob = 0.0
    max_cand_len = max(len(s) for s in cand_seqs)
    p_len = prompt_ids.size(1)

    for seq, tf_out in zip(cand_seqs, cand_teacher_outs):
        if len(seq) == 1:
            probs0 = F.softmax(cached_prompt_logits, dim=-1)
            total_seq_prob += float(probs0[seq[0]].item())
        else:
            log_prob_sum = 0.0
            for t_off, tok_id in enumerate(seq):
                pos = p_len - 1 + t_off
                if layer_idx == n_layers - 1:
                    l_vec = tf_out.logits[0, pos].float()
                else:
                    h_pos = tf_out.hidden_states[layer_idx + 1][0, pos]
                    if tuned_lens is not None:
                        h_pos = tuned_lens(h_pos.float().unsqueeze(0), layer_idx).to(model_dtype)[0]
                    l_vec = _project_intermediate(h_pos.unsqueeze(0), final_norm, lm_head)[0].float()
                log_prob_sum += float(F.log_softmax(l_vec, dim=-1)[tok_id].item())
            total_seq_prob += float(np.exp(log_prob_sum))

    first_tok = int(torch.argmax(cached_prompt_logits).item())
    gen_ids = [first_tok]
    if max_cand_len > 1 or tokenizer.decode([first_tok]).strip() == "":
        cur = torch.cat(
            [prompt_ids, torch.tensor([[first_tok]], dtype=torch.long, device=prompt_ids.device)],
            dim=1,
        )
        for _ in range(max_cand_len):
            out = model(input_ids=cur, output_hidden_states=True, use_cache=False)
            if layer_idx == n_layers - 1:
                l_vec = out.logits[0, -1].float()
            else:
                h_last = out.hidden_states[layer_idx + 1][0, -1]
                if tuned_lens is not None:
                    h_last = tuned_lens(h_last.float().unsqueeze(0), layer_idx).to(model_dtype)[0]
                l_vec = _project_intermediate(h_last.unsqueeze(0), final_norm, lm_head)[0].float()
            nxt = int(torch.argmax(l_vec).item())
            gen_ids.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=prompt_ids.device)], dim=1)

    decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
    pred_norm = _normalize_answer_str(decoded)
    cand_norms = {_normalize_answer_str(tokenizer.decode(s, skip_special_tokens=True)) for s in cand_seqs}
    exact_match = int(pred_norm in cand_norms)
    return min(1.0, total_seq_prob), exact_match, decoded.strip()


@torch.no_grad()
def evaluate_lenses_by_tier(
    model,
    tokenizer,
    tuned_lens: TunedLens,
    device: torch.device,
) -> Dict[str, object]:
    """Compute Logit Lens & Tuned Lens complete-answer probability, exact match, and KL by layer."""
    layers, final_norm, lm_head = _get_transformer_backbone(model)
    n_layers = len(layers)
    model_dtype = next(model.parameters()).dtype

    results: Dict[str, Dict[str, List[float]]] = {}
    sample_trajectories: Dict[str, Dict[str, object]] = {}
    max_final_kl = 0.0

    for tier_name, prompts in PROMPT_TIERS.items():
        raw_em = np.zeros(n_layers)
        raw_prob = np.zeros(n_layers)
        raw_kl = np.zeros(n_layers)
        tuned_em = np.zeros(n_layers)
        tuned_prob = np.zeros(n_layers)
        tuned_kl = np.zeros(n_layers)

        for p_idx, (prompt, target_strs) in enumerate(prompts):
            cand_seqs = _candidate_token_seqs(tokenizer, target_strs)
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_ids = enc["input_ids"]
            out = model(**enc, output_hidden_states=True, use_cache=False)

            # Precompute teacher-forced forward passes ONCE per multi-token candidate (72x speedup)
            cand_teacher_outs: List[Optional[object]] = []
            for seq in cand_seqs:
                if len(seq) == 1:
                    cand_teacher_outs.append(None)
                else:
                    full_ids = torch.cat(
                        [prompt_ids, torch.tensor([seq[:-1]], dtype=torch.long, device=device)],
                        dim=1,
                    )
                    cand_teacher_outs.append(model(input_ids=full_ids, output_hidden_states=True, use_cache=False))

            final_logits = out.logits[0, -1].float()
            p_final = F.softmax(final_logits, dim=-1)

            traj_raw: List[str] = []
            traj_tuned: List[str] = []

            for l_idx in range(n_layers):
                if l_idx == n_layers - 1:
                    logits_raw = final_logits
                    logits_t = final_logits
                else:
                    h_l = out.hidden_states[l_idx + 1][0, -1]
                    logits_raw = _project_intermediate(h_l.unsqueeze(0), final_norm, lm_head)[0].float()
                    h_t = tuned_lens(h_l.float().unsqueeze(0), l_idx).to(model_dtype)
                    logits_t = _project_intermediate(h_t, final_norm, lm_head)[0].float()

                kl_r = float(F.kl_div(F.log_softmax(logits_raw, dim=-1), p_final, reduction="sum").item())
                kl_t = float(F.kl_div(F.log_softmax(logits_t, dim=-1), p_final, reduction="sum").item())
                raw_kl[l_idx] += kl_r
                tuned_kl[l_idx] += kl_t
                if l_idx == n_layers - 1:
                    max_final_kl = max(max_final_kl, abs(kl_r), abs(kl_t))

                p_r, em_r, dec_r = _score_complete_answer_at_layer(
                    model, tokenizer, prompt_ids, cand_seqs, cand_teacher_outs, l_idx, n_layers,
                    final_norm, lm_head, None, model_dtype, logits_raw,
                )
                p_t, em_t, dec_t = _score_complete_answer_at_layer(
                    model, tokenizer, prompt_ids, cand_seqs, cand_teacher_outs, l_idx, n_layers,
                    final_norm, lm_head, tuned_lens, model_dtype, logits_t,
                )
                raw_prob[l_idx] += p_r
                raw_em[l_idx] += float(em_r)
                tuned_prob[l_idx] += p_t
                tuned_em[l_idx] += float(em_t)

                if p_idx == 0:
                    traj_raw.append(dec_r)
                    traj_tuned.append(dec_t)

            if p_idx == 0:
                sample_trajectories[tier_name] = {
                    "prompt": prompt,
                    "expected": target_strs[0],
                    "raw_pred_by_layer": traj_raw,
                    "tuned_pred_by_layer": traj_tuned,
                }

        n_p = len(prompts)
        results[tier_name] = {
            "raw_exact_match": (raw_em / n_p).tolist(),
            "raw_complete_prob": (raw_prob / n_p).tolist(),
            "raw_kl": (raw_kl / n_p).tolist(),
            "tuned_exact_match": (tuned_em / n_p).tolist(),
            "tuned_complete_prob": (tuned_prob / n_p).tolist(),
            "tuned_kl": (tuned_kl / n_p).tolist(),
        }

    assert max_final_kl < 1e-4, f"Final layer KL sanity check failed: {max_final_kl}"
    return {
        "n_layers": n_layers,
        "final_layer_max_kl": max_final_kl,
        "tiers": results,
        "sample_trajectories": sample_trajectories,
    }


@torch.no_grad()
def simulated_early_exit_generation(
    model,
    tokenizer,
    tuned_lens: TunedLens,
    device: torch.device,
    max_new_tokens: int = 14,
) -> Dict[str, object]:
    """SIMULATED early-exit generation via full-backbone forward passes + Tuned Lens readout.

    Note: Each step runs the full backbone to read intermediate hidden states safely across
    transformers versions; this evaluates intermediate representation quality ONLY and makes
    no claim of wall-clock compute savings (unlike native LayerSkip truncation).
    """
    layers, final_norm, lm_head = _get_transformer_backbone(model)
    n_layers = len(layers)
    model_dtype = next(model.parameters()).dtype

    exit_depths = sorted(set([
        max(1, n_layers // 6),
        max(2, n_layers // 3),
        max(3, n_layers // 2),
        max(4, (2 * n_layers) // 3),
        max(5, (5 * n_layers) // 6),
        n_layers,
    ]))

    generations: Dict[str, Dict[str, str]] = {}
    for label, prompt in SIMULATED_EARLY_EXIT_PROMPTS:
        generations[label] = {"prompt": prompt}
        for depth in exit_depths:
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
            for _ in range(max_new_tokens):
                out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
                if depth == n_layers:
                    next_logits = out.logits[0, -1]
                else:
                    h_d = out.hidden_states[depth][0, -1]
                    h_t = tuned_lens(h_d.float().unsqueeze(0), depth - 1).to(model_dtype)
                    next_logits = _project_intermediate(h_t, final_norm, lm_head)[0]
                next_tok = torch.argmax(next_logits).view(1, 1)
                ids = torch.cat([ids, next_tok], dim=1)
                if next_tok.item() == tokenizer.eos_token_id:
                    break
            completion = tokenizer.decode(ids[0], skip_special_tokens=True)[len(prompt) :]
            generations[label][f"sim_exit_layer_{depth}"] = completion.strip()

    return {
        "mode": "simulated_early_exit_full_backbone_tuned_lens",
        "compute_savings_claimed": False,
        "generations": generations,
    }


@torch.no_grad()
def analyze_neurons_and_cognitive_core(
    model,
    tokenizer,
    device: torch.device,
) -> Dict[str, object]:
    """Measure Attention vs. MLP share on Facts vs. Fact-Free Logic + Real-3B drone gating mini-test."""
    layers, _, _ = _get_transformer_backbone(model)
    n_layers = len(layers)

    cat_attn_norms: Dict[str, np.ndarray] = {}
    cat_mlp_norms: Dict[str, np.ndarray] = {}
    cat_mlp_mean_acts: Dict[str, List[torch.Tensor]] = {}

    for cat_name, texts in SELECTIVITY_CORPUS.items():
        attn_accum = np.zeros(n_layers)
        mlp_accum = np.zeros(n_layers)
        act_accum: List[Optional[torch.Tensor]] = [None for _ in range(n_layers)]
        tok_counts = np.zeros(n_layers)

        handles = []
        try:
            for l_idx, layer in enumerate(layers):
                def _make_attn_hook(idx: int):
                    def _hook(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        attn_accum[idx] += float(t.float().norm(dim=-1).mean().item())
                    return _hook

                def _make_mlp_hook(idx: int):
                    def _hook(_mod, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        mlp_accum[idx] += float(t.float().norm(dim=-1).mean().item())
                    return _hook

                def _make_down_pre_hook(idx: int):
                    def _pre_hook(_mod, inp):
                        act = inp[0].detach().float().abs()
                        mean_vec = act.mean(dim=(0, 1)).cpu()
                        act_accum[idx] = mean_vec if act_accum[idx] is None else (act_accum[idx] + mean_vec)
                        tok_counts[idx] += 1.0
                    return _pre_hook

                handles.append(layer.self_attn.register_forward_hook(_make_attn_hook(l_idx)))
                handles.append(layer.mlp.register_forward_hook(_make_mlp_hook(l_idx)))
                handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l_idx)))

            for txt in texts:
                enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=96).to(device)
                model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        cat_attn_norms[cat_name] = attn_accum / max(1, len(texts))
        cat_mlp_norms[cat_name] = mlp_accum / max(1, len(texts))
        cat_mlp_mean_acts[cat_name] = [
            (act_accum[l] / max(1.0, tok_counts[l])) for l in range(n_layers)
        ]

    other_cats = ["memorized_facts", "fact_free_logic", "general_control"]
    drone_selectivity_by_layer: List[torch.Tensor] = []
    layer_peak_selectivity: List[float] = []
    for l_idx in range(n_layers):
        other_mean = sum(cat_mlp_mean_acts[c][l_idx] for c in other_cats) / len(other_cats)
        sel = cat_mlp_mean_acts["drone_engineering"][l_idx] - other_mean
        drone_selectivity_by_layer.append(sel)
        layer_peak_selectivity.append(float(sel.topk(min(20, sel.numel())).values.mean().item()))

    def _eval_nll(texts: List[str], masks: Optional[Dict[int, torch.Tensor]] = None) -> float:
        handles = []
        try:
            if masks is not None:
                for l_idx, mask_vec in masks.items():
                    m_dev = mask_vec.to(device)

                    def _make_ablate(m_local: torch.Tensor):
                        def _pre_hook(_mod, inp):
                            x = inp[0]
                            return (x * m_local.to(x.dtype),) + inp[1:]
                        return _pre_hook

                    handles.append(layers[l_idx].mlp.down_proj.register_forward_pre_hook(_make_ablate(m_dev)))

            total_nll, total_toks = 0.0, 0
            for txt in texts:
                enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=96).to(device)
                ids = enc["input_ids"]
                if ids.size(1) < 2:
                    continue
                out = model(**enc, use_cache=False)
                shift_logits = out.logits[:, :-1, :].float()
                shift_labels = ids[:, 1:]
                total_nll += float(
                    F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction="sum").item()
                )
                total_toks += shift_labels.numel()
            return total_nll / max(1, total_toks)
        finally:
            for h in handles:
                h.remove()

    all_scores = torch.cat(drone_selectivity_by_layer)
    sorted_idx = torch.argsort(all_scores, descending=True, stable=True)

    gating_sweep: List[Dict[str, float]] = []
    base_drone_nll = _eval_nll(DRONE_HELD_OUT, None)
    base_gen_nll = _eval_nll(GENERAL_HELD_OUT, None)
    gating_sweep.append({
        "ablation_frac": 0.0,
        "drone_nll": base_drone_nll,
        "general_nll": base_gen_nll,
        "delta_drone_nll": 0.0,
        "delta_general_nll": 0.0,
    })

    for frac in (0.01, 0.02, 0.05):
        k = max(1, int(round(all_scores.numel() * frac)))
        flat_mask = torch.ones(all_scores.numel(), dtype=torch.float32)
        flat_mask[sorted_idx[:k]] = 0.0
        masks: Dict[int, torch.Tensor] = {}
        offset = 0
        for l_idx, sel in enumerate(drone_selectivity_by_layer):
            n_u = sel.numel()
            masks[l_idx] = flat_mask[offset : offset + n_u]
            offset += n_u
        d_nll = _eval_nll(DRONE_HELD_OUT, masks)
        g_nll = _eval_nll(GENERAL_HELD_OUT, masks)
        gating_sweep.append({
            "ablation_frac": frac,
            "drone_nll": d_nll,
            "general_nll": g_nll,
            "delta_drone_nll": d_nll - base_drone_nll,
            "delta_general_nll": g_nll - base_gen_nll,
        })

    mlp_share_facts = (
        cat_mlp_norms["memorized_facts"]
        / np.maximum(1e-6, cat_attn_norms["memorized_facts"] + cat_mlp_norms["memorized_facts"])
    ).tolist()
    mlp_share_logic = (
        cat_mlp_norms["fact_free_logic"]
        / np.maximum(1e-6, cat_attn_norms["fact_free_logic"] + cat_mlp_norms["fact_free_logic"])
    ).tolist()

    return {
        "mlp_share_memorized_facts": mlp_share_facts,
        "mlp_share_fact_free_logic": mlp_share_logic,
        "drone_layer_peak_selectivity": layer_peak_selectivity,
        "real_llm_drone_gating_sweep": gating_sweep,
    }


def plot_exp1_results(exp1_data: Dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lens = exp1_data["lens_eval"]
    n_layers = lens["n_layers"]
    x = np.arange(1, n_layers + 1)
    tiers = lens["tiers"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for tier_name, stats in tiers.items():
        label = tier_name.replace("_", " ").title()
        axes[0].plot(x, stats["raw_complete_prob"], marker="o", markersize=3, label=label)
        axes[1].plot(x, stats["tuned_complete_prob"], marker="o", markersize=3, label=label)

    axes[0].set_title("Raw Logit Lens: Complete Answer Probability by Layer")
    axes[1].set_title("Low-Rank Tuned Lens: Complete Answer Probability by Layer")
    for ax in axes:
        ax.set_xlabel("Transformer Layer")
        ax.set_ylabel("Mean Complete-Answer Probability")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "exp1_layer_emergence.png", dpi=150)
    plt.close(fig)

    cog = exp1_data["cognitive_core_and_neurons"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    axes[0].plot(x, cog["mlp_share_memorized_facts"], label="Memorized Facts (MLP share)", linewidth=2)
    axes[0].plot(x, cog["mlp_share_fact_free_logic"], label="Fact-Free Logic (MLP share)", linewidth=2, linestyle="--")
    axes[0].set_title("Cognitive Core Probe: MLP vs. Attention Share by Layer")
    axes[0].set_xlabel("Transformer Layer")
    axes[0].set_ylabel("||MLP|| / (||Attn|| + ||MLP||)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].bar(x, cog["drone_layer_peak_selectivity"], color="#2563eb", alpha=0.85)
    axes[1].set_title("Top-20 Drone-Selective MLP Neuron Score by Layer")
    axes[1].set_xlabel("Transformer Layer")
    axes[1].set_ylabel("Mean Selectivity (Drone - Control)")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_neuron_selectivity.png", dpi=150)
    plt.close(fig)


def run_experiment_1(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    out_dir: str | Path = "results",
    tuned_lens_steps: int = 80,
) -> Dict[str, object]:
    """Run Experiment 1 end-to-end and persist JSON + PNG artifacts."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        major_cc = torch.cuda.get_device_capability(0)[0]
        dtype = torch.bfloat16 if (major_cc >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    else:
        dtype = torch.float32

    print(f"[Exp 1] Loading {model_name} on {device} ({dtype})...")
    token = os.environ.get("HF_TOKEN") or None
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        token=token,
    ).to(device)
    model.eval()

    print(f"[Exp 1] Training Low-Rank Tuned Lens ({tuned_lens_steps} steps, per-layer backward)...")
    tuned_lens, calib_stats = train_tuned_lens(model, tokenizer, device, steps=tuned_lens_steps)

    print("[Exp 1] Evaluating Logit Lens vs. Tuned Lens (complete-answer scoring) across all 6 tiers...")
    lens_eval = evaluate_lenses_by_tier(model, tokenizer, tuned_lens, device)

    print("[Exp 1] Running simulated early-exit multi-token generation...")
    sim_gen = simulated_early_exit_generation(model, tokenizer, tuned_lens, device)

    print("[Exp 1] Analyzing Facts vs. Fact-Free Logic & Drone Neuron Selectivity...")
    cog_and_neurons = analyze_neurons_and_cognitive_core(model, tokenizer, device)

    exp1_results = {
        "model_name": model_name,
        "device": str(device),
        "dtype": str(dtype),
        "tuned_lens_calibration": calib_stats,
        "lens_eval": lens_eval,
        "simulated_early_exit": sim_gen,
        "cognitive_core_and_neurons": cog_and_neurons,
    }

    with open(out_path / "exp1_real_llm_results.json", "w", encoding="utf-8") as f:
        json.dump(exp1_results, f, indent=2)

    plot_exp1_results(exp1_results, out_path)

    del tuned_lens, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Exp 1] Complete! Saved results & plots to {out_path}")
    return exp1_results
