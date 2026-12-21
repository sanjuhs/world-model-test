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


def _normalize_answer_str(text: str, is_numeric: bool = False) -> str:
    """Normalize leading answer token using the EXACT same continuation rules as boundary scoring:
      - Text answers include '_' and internal '-' (so 'foo_bar' != 'foo').
      - Numeric answers include decimal/comma/underscore/hyphen/fraction continuations WITH optional spaces
        around '/' (so '12.5', '12,000', '12_34', '12-34', '12/5', '12/ 5', '12 / 5', '123', and '12a'
        all stay != '12', while '12.', '12, ', and '12 is' normalize cleanly to '12').
    """
    cleaned = text.strip()
    if is_numeric:
        m = re.match(
            r"([0-9]+(?:(?:\s*/\s*|[.,_-])[0-9A-Za-z_]+|[A-Za-z_][A-Za-z0-9_]*|/)+|[0-9]+|[A-Za-z0-9_]+)",
            cleaned,
        )
        return re.sub(r"\s+", "", (m.group(1) if m else cleaned)).lower()
    m = re.match(r"([A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*)", cleaned)
    return (m.group(1) if m else cleaned).lower()


def _get_eos_token_ids(model, tokenizer) -> set[int]:
    """Collect all EOS token IDs (e.g., Qwen2.5 uses both <|im_end|> and <|endoftext|>)."""
    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "eos_token_id", None) is not None:
        raw = gen_cfg.eos_token_id
        if isinstance(raw, (list, tuple, set)):
            eos_ids.update(int(x) for x in raw)
        else:
            eos_ids.add(int(raw))
    return eos_ids


def _build_boundary_token_masks(
    tokenizer,
    vocab_size: int,
    eos_ids: set[int],
) -> Dict[str, object]:
    """Classify every vocab token by its decoded prefix into masks supporting tokenization-invariant
    numeric boundary probability (including standalone '.', ',', and horizontal whitespace followed by '/').
    """
    text_mask = torch.zeros(vocab_size, dtype=torch.bool)
    num_non_punct_mask = torch.zeros(vocab_size, dtype=torch.bool)
    digit_prefix_mask = torch.zeros(vocab_size, dtype=torch.bool)
    slash_or_horiz_ws_mask = torch.zeros(vocab_size, dtype=torch.bool)
    standalone_dot_mask = torch.zeros(vocab_size, dtype=torch.bool)
    standalone_comma_mask = torch.zeros(vocab_size, dtype=torch.bool)
    standalone_space_mask = torch.zeros(vocab_size, dtype=torch.bool)
    tok_vocab = tokenizer.get_vocab()

    for eid in eos_ids:
        if 0 <= eid < vocab_size:
            text_mask[eid] = True
            num_non_punct_mask[eid] = True

    dot_ids = tokenizer.encode(".", add_special_tokens=False)
    dot_token_id = dot_ids[0] if len(dot_ids) == 1 else None
    comma_ids = tokenizer.encode(",", add_special_tokens=False)
    comma_token_id = comma_ids[0] if len(comma_ids) == 1 else None
    space_ids = tokenizer.encode(" ", add_special_tokens=False)
    space_token_id = space_ids[0] if len(space_ids) == 1 else None

    for tid in range(min(vocab_size, max(tok_vocab.values()) + 1 if tok_vocab else vocab_size)):
        if text_mask[tid]:
            continue
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        if not piece:
            continue
        ch0 = piece[0]
        stripped_piece = piece.lstrip()
        is_horiz_ws_only = (piece.strip() == "" and "\n" not in piece and "\r" not in piece)
        if ch0.isdigit():
            digit_prefix_mask[tid] = True
        if stripped_piece.startswith("/") or is_horiz_ws_only:
            # Post-space rejection mask: reject '/' AND any chained horizontal whitespace (' ', '  ', '\t')
            # so split '12' + ' ' + ' ' + '/' and '12' + ' ' + '\t' + '/' never overcount the lower bound!
            slash_or_horiz_ws_mask[tid] = True
        if not (ch0.isalnum() or ch0 in ("_", "-")):
            text_mask[tid] = True
            if piece == ".":
                standalone_dot_mask[tid] = True
            elif piece == ",":
                standalone_comma_mask[tid] = True
            elif space_token_id is not None and tid == space_token_id:
                standalone_space_mask[tid] = True
            elif is_horiz_ws_only:
                continue
            elif ch0 == "/" or stripped_piece.startswith("/"):
                continue
            else:
                is_num_cont = (ch0 in (".", ",") and len(piece) > 1 and piece[1].isdigit())
                if not is_num_cont:
                    num_non_punct_mask[tid] = True

    return {
        "text_boundary_mask": text_mask,
        "num_non_punct_mask": num_non_punct_mask,
        "digit_prefix_mask": digit_prefix_mask,
        "slash_or_horiz_ws_mask": slash_or_horiz_ws_mask,
        "standalone_dot_mask": standalone_dot_mask,
        "standalone_comma_mask": standalone_comma_mask,
        "standalone_space_mask": standalone_space_mask,
        "dot_token_id": dot_token_id,
        "comma_token_id": comma_token_id,
        "space_token_id": space_token_id,
    }


def _candidate_token_seqs(tokenizer, candidates: List[str]) -> List[List[int]]:
    """Build distinct complete token sequences for valid answer strings.

    Preserves distinct valid shorter candidates (e.g. 'C' alongside 'Celsius') because
    boundary-terminated probability P(seq, boundary) makes them mutually exclusive.
    """
    seqs: List[List[int]] = []
    seen = set()
    for cand in candidates:
        for variant in (f" {cand}", cand):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if not ids:
                continue
            if tokenizer.decode([ids[0]]).strip() != "" or len(ids) >= 2:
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

    # GradScaler prevents FP16 gradient underflow on T4 when backpropagating through frozen FP16 lm_head/norm!
    use_fp16_scaler = (device.type == "cuda" and model_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    verified_successful_step = False
    overflow_steps = 0
    completed_optimizer_steps = 0
    first_valid_nonzero_translators = 0
    first_valid_zero_indices: List[int] = []
    first_valid_nonfinite_indices: List[int] = []
    first_valid_mean_grad_norm = 0.0

    tuned_lens.train()
    for step_idx in range(steps):
        perm = torch.randperm(n_train)[:batch_size]
        p_target = train_probs[perm].to(device)
        optimizer.zero_grad()

        # Per-layer backward (independent translators -> no /n_inter shrinkage, only 1 (B,V) graph in VRAM!)
        for l_idx in range(n_inter):
            h_in = train_h[l_idx][perm].to(device)
            h_trans = tuned_lens(h_in, l_idx).to(model_dtype)
            logits_l = _project_intermediate(h_trans, final_norm, lm_head).float()
            if not torch.isfinite(logits_l).all():
                raise FloatingPointError(f"Non-finite Tuned Lens logits at step {step_idx}, layer {l_idx}")
            log_p_l = F.log_softmax(logits_l, dim=-1)
            kl = F.kl_div(log_p_l, p_target, reduction="batchmean")
            if not torch.isfinite(kl):
                raise FloatingPointError(f"Non-finite Tuned Lens KL at step {step_idx}, layer {l_idx}")
            scaler.scale(kl).backward()
            del h_in, h_trans, logits_l, log_p_l, kl

        scale_before = scaler.get_scale() if use_fp16_scaler else 1.0
        scaler.unscale_(optimizer)

        if not verified_successful_step:
            nonfinite_idx: List[int] = []
            zero_idx: List[int] = []
            norms: List[float] = []
            for l_idx in range(n_inter):
                has_nonfinite = False
                norm_sq = 0.0
                for p in tuned_lens.translators[l_idx].parameters():
                    if p.grad is None:
                        continue
                    if not torch.isfinite(p.grad).all():
                        has_nonfinite = True
                        break
                    norm_sq += float(p.grad.detach().float().pow(2).sum().item())
                if has_nonfinite:
                    nonfinite_idx.append(l_idx)
                else:
                    gn = float(np.sqrt(norm_sq))
                    norms.append(gn)
                    if gn == 0.0:
                        zero_idx.append(l_idx)

        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale() if use_fp16_scaler else 1.0

        # Track ALL skipped overflow updates vs. completed optimizer updates across the full loop!
        step_overflowed = use_fp16_scaler and (scale_after < scale_before)
        if step_overflowed:
            overflow_steps += 1
        else:
            completed_optimizer_steps += 1
            if not verified_successful_step:
                verified_successful_step = True
                first_valid_nonfinite_indices = nonfinite_idx
                first_valid_zero_indices = zero_idx
                first_valid_nonzero_translators = n_inter - len(nonfinite_idx) - len(zero_idx)
                first_valid_mean_grad_norm = float(np.mean(norms)) if norms else 0.0
                if nonfinite_idx:
                    raise FloatingPointError(
                        f"Non-finite Tuned Lens gradients on non-overflow step {step_idx} "
                        f"at layers {nonfinite_idx}."
                    )
                if zero_idx:
                    raise RuntimeError(
                        f"Tuned Lens gradient underflow on step {step_idx}: "
                        f"{len(zero_idx)}/{n_inter} translators received zero grad "
                        f"(layers={zero_idx[:10]}, dtype={model_dtype}, scaler={use_fp16_scaler})."
                    )

    if not verified_successful_step:
        raise RuntimeError(
            f"Tuned Lens never completed a non-overflow optimizer step ({overflow_steps}/{steps} overflowed)."
        )

    # Evaluate held-out KL before vs. after Tuned Lens (disjoint documents)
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
            rk = float(F.kl_div(raw_lp, p_val, reduction="batchmean").item())
            tk = float(F.kl_div(tuned_lp, p_val, reduction="batchmean").item())
            assert np.isfinite(rk) and np.isfinite(tk), f"Non-finite held-out KL at layer {l_idx}"
            raw_val_kls.append(rk)
            tuned_val_kls.append(tk)

    calib_stats = {
        "n_train_tokens": float(n_train),
        "n_val_tokens": float(n_val),
        "use_fp16_grad_scaler": bool(use_fp16_scaler),
        "total_steps_requested": int(steps),
        "completed_optimizer_steps": int(completed_optimizer_steps),
        "fp16_overflow_steps": int(overflow_steps),
        "first_valid_step_nonzero_translators": int(first_valid_nonzero_translators),
        "first_valid_step_total_translators": int(n_inter),
        "first_valid_step_zero_indices": first_valid_zero_indices,
        "first_valid_step_nonfinite_indices": first_valid_nonfinite_indices,
        "first_valid_step_mean_grad_norm": first_valid_mean_grad_norm,
        "mean_raw_val_kl": float(np.mean(raw_val_kls)),
        "mean_tuned_val_kl": float(np.mean(tuned_val_kls)),
    }
    print(
        f"[Exp 1] Tuned Lens verified grads: {first_valid_nonzero_translators}/{n_inter} "
        f"(completed_steps={completed_optimizer_steps}/{steps}, overflow_steps={overflow_steps}, "
        f"mean_norm={first_valid_mean_grad_norm:.4f}) | "
        f"held-out KL: raw={calib_stats['mean_raw_val_kl']:.3f} -> tuned={calib_stats['mean_tuned_val_kl']:.3f}"
    )
    return tuned_lens, calib_stats


@torch.no_grad()
def _score_complete_answer_at_layer(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    cand_seqs: List[List[int]],
    cand_teacher_outs: List[object],
    cand_dot_outs: List[Optional[object]],
    cand_comma_outs: List[Optional[object]],
    cand_space_outs: List[Optional[object]],
    layer_idx: int,
    n_layers: int,
    final_norm: nn.Module,
    lm_head: nn.Module,
    tuned_lens: Optional[TunedLens],
    model_dtype: torch.dtype,
    cached_prompt_logits: torch.Tensor,
    eos_ids: set[int],
    boundary_mask: torch.Tensor,
    is_numeric_target: bool,
    masks: Dict[str, object],
) -> Tuple[float, int, str]:
    """Compute tokenization-invariant boundary-terminated complete answer probability and exact match.

    For numeric answers, accounts for:
      - standalone '.' followed by digit ('12' + '.' + '5')
      - standalone ',' followed by digit ('12' + ',' + '000')
      - standalone whitespace followed by '/' ('12' + ' ' + '/' + ' 5')
    in BOTH probability and greedy decoding lookahead!
    """
    if not torch.isfinite(cached_prompt_logits).all():
        raise FloatingPointError(f"Non-finite prompt logits at layer {layer_idx}")

    digit_prefix_mask: torch.Tensor = masks["digit_prefix_mask"]  # type: ignore[assignment]
    slash_or_horiz_ws_mask: torch.Tensor = masks["slash_or_horiz_ws_mask"]  # type: ignore[assignment]
    standalone_dot_mask: torch.Tensor = masks["standalone_dot_mask"]  # type: ignore[assignment]
    standalone_comma_mask: torch.Tensor = masks["standalone_comma_mask"]  # type: ignore[assignment]
    standalone_space_mask: torch.Tensor = masks["standalone_space_mask"]  # type: ignore[assignment]

    total_seq_prob = 0.0
    max_cand_len = max(len(s) for s in cand_seqs)
    p_len = prompt_ids.size(1)

    def _cond_not_in_mask_after(cond_out, d_pos: int, reject_mask: torch.Tensor) -> float:
        if layer_idx == n_layers - 1:
            d_vec = cond_out.logits[0, d_pos].float()
        else:
            h_d = cond_out.hidden_states[layer_idx + 1][0, d_pos]
            if tuned_lens is not None:
                h_d = tuned_lens(h_d.float().unsqueeze(0), layer_idx).to(model_dtype)[0]
            d_vec = _project_intermediate(h_d.unsqueeze(0), final_norm, lm_head)[0].float()
        d_probs = F.softmax(d_vec, dim=-1)
        if not torch.isfinite(d_probs).all():
            raise FloatingPointError(f"Non-finite post-boundary probs at layer {layer_idx}")
        return max(0.0, 1.0 - float(d_probs[reject_mask.to(d_probs.device)].sum().item()))

    for seq, tf_out, dot_out, comma_out, space_out in zip(
        cand_seqs, cand_teacher_outs, cand_dot_outs, cand_comma_outs, cand_space_outs
    ):
        log_prob_sum = 0.0
        for t_off, tok_id in enumerate(seq):
            pos = p_len - 1 + t_off
            if t_off == 0:
                l_vec = cached_prompt_logits
            elif layer_idx == n_layers - 1:
                l_vec = tf_out.logits[0, pos].float()
            else:
                h_pos = tf_out.hidden_states[layer_idx + 1][0, pos]
                if tuned_lens is not None:
                    h_pos = tuned_lens(h_pos.float().unsqueeze(0), layer_idx).to(model_dtype)[0]
                l_vec = _project_intermediate(h_pos.unsqueeze(0), final_norm, lm_head)[0].float()
            if not torch.isfinite(l_vec).all():
                raise FloatingPointError(f"Non-finite candidate logits at layer {layer_idx}")
            log_prob_sum += float(F.log_softmax(l_vec, dim=-1)[tok_id].item())

        b_pos = p_len - 1 + len(seq)
        if layer_idx == n_layers - 1:
            b_vec = tf_out.logits[0, b_pos].float()
        else:
            h_b = tf_out.hidden_states[layer_idx + 1][0, b_pos]
            if tuned_lens is not None:
                h_b = tuned_lens(h_b.float().unsqueeze(0), layer_idx).to(model_dtype)[0]
            b_vec = _project_intermediate(h_b.unsqueeze(0), final_norm, lm_head)[0].float()
        b_probs = F.softmax(b_vec, dim=-1)
        if not torch.isfinite(b_probs).all():
            raise FloatingPointError(f"Non-finite boundary probs at layer {layer_idx}")

        p_boundary = float(b_probs[boundary_mask.to(b_probs.device)].sum().item())
        if is_numeric_target:
            if dot_out is not None and standalone_dot_mask.any():
                p_dot = float(b_probs[standalone_dot_mask.to(b_probs.device)].sum().item())
                if p_dot > 0.0:
                    p_boundary += p_dot * _cond_not_in_mask_after(dot_out, p_len + len(seq), digit_prefix_mask)
            if comma_out is not None and standalone_comma_mask.any():
                p_comma = float(b_probs[standalone_comma_mask.to(b_probs.device)].sum().item())
                if p_comma > 0.0:
                    p_boundary += p_comma * _cond_not_in_mask_after(comma_out, p_len + len(seq), digit_prefix_mask)
            if space_out is not None and standalone_space_mask.any():
                p_space = float(b_probs[standalone_space_mask.to(b_probs.device)].sum().item())
                if p_space > 0.0:
                    p_boundary += p_space * _cond_not_in_mask_after(
                        space_out, p_len + len(seq), slash_or_horiz_ws_mask
                    )

        seq_prob = float(np.exp(log_prob_sum)) * p_boundary
        if not np.isfinite(seq_prob):
            raise FloatingPointError(f"Non-finite complete answer prob at layer {layer_idx}")
        total_seq_prob += seq_prob

    # Greedy completion with continuation lookahead: for numeric targets, do NOT stop right on
    # trailing horizontal space ('12 ') until at least one non-space lookahead token confirms it
    # is NOT a split slash ('12' + ' ' + '/' + ' 5')!
    first_tok = int(torch.argmax(cached_prompt_logits).item())
    gen_ids: List[int] = []
    if first_tok not in eos_ids:
        gen_ids.append(first_tok)
        cur = torch.cat(
            [prompt_ids, torch.tensor([[first_tok]], dtype=torch.long, device=prompt_ids.device)],
            dim=1,
        )
        max_steps = max_cand_len + 6
        for _ in range(max_steps):
            decoded_so_far = tokenizer.decode(gen_ids, skip_special_tokens=False)
            stripped = decoded_so_far.lstrip()
            if stripped:
                if is_numeric_target:
                    # Stop on newline/strong punctuation (not continuation punct), OR after space + non-slash lookahead!
                    if re.search(r"[\n\r;!?)\"]$", stripped) and not re.search(r"[/.,_-]\s*$", stripped):
                        break
                    if re.search(r"^[0-9]+[ \t]+[^/\s]", stripped):
                        break
                else:
                    if re.search(r"[\s;!?)\"]$", stripped) and not re.search(r"[/.,_-]\s*$", stripped):
                        break
            out = model(input_ids=cur, output_hidden_states=True, use_cache=False)
            if layer_idx == n_layers - 1:
                l_vec = out.logits[0, -1].float()
            else:
                h_last = out.hidden_states[layer_idx + 1][0, -1]
                if tuned_lens is not None:
                    h_last = tuned_lens(h_last.float().unsqueeze(0), layer_idx).to(model_dtype)[0]
                l_vec = _project_intermediate(h_last.unsqueeze(0), final_norm, lm_head)[0].float()
            if not torch.isfinite(l_vec).all():
                raise FloatingPointError(f"Non-finite greedy decode logits at layer {layer_idx}")
            nxt = int(torch.argmax(l_vec).item())
            if nxt in eos_ids:
                break
            gen_ids.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=prompt_ids.device)], dim=1)

    decoded = tokenizer.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
    pred_norm = _normalize_answer_str(decoded, is_numeric=is_numeric_target)
    cand_norms = {
        _normalize_answer_str(tokenizer.decode(s, skip_special_tokens=False), is_numeric=is_numeric_target)
        for s in cand_seqs
    }
    exact_match = int(bool(pred_norm) and pred_norm in cand_norms)
    return min(1.0, total_seq_prob), exact_match, decoded.strip()


@torch.no_grad()
def evaluate_lenses_by_tier(
    model,
    tokenizer,
    tuned_lens: TunedLens,
    device: torch.device,
) -> Dict[str, object]:
    """Compute Logit Lens & Tuned Lens boundary-terminated answer probability, exact match, and KL."""
    layers, final_norm, lm_head = _get_transformer_backbone(model)
    n_layers = len(layers)
    model_dtype = next(model.parameters()).dtype
    eos_ids = _get_eos_token_ids(model, tokenizer)
    vocab_size = lm_head.weight.size(0)
    masks = _build_boundary_token_masks(tokenizer, vocab_size, eos_ids)
    text_boundary_mask: torch.Tensor = masks["text_boundary_mask"]  # type: ignore[assignment]
    num_non_punct_mask: torch.Tensor = masks["num_non_punct_mask"]  # type: ignore[assignment]
    dot_token_id: Optional[int] = masks["dot_token_id"]  # type: ignore[assignment]
    comma_token_id: Optional[int] = masks["comma_token_id"]  # type: ignore[assignment]
    space_token_id: Optional[int] = masks["space_token_id"]  # type: ignore[assignment]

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
            is_numeric_target = all(t.strip().isdigit() for t in target_strs)
            active_boundary_mask = num_non_punct_mask if is_numeric_target else text_boundary_mask
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_ids = enc["input_ids"]
            out = model(**enc, output_hidden_states=True, use_cache=False)

            # Precompute teacher-forced forward passes ONCE per candidate (+ '.', ',', ' ' lookahead for numeric)
            cand_teacher_outs: List[object] = []
            cand_dot_outs: List[Optional[object]] = []
            cand_comma_outs: List[Optional[object]] = []
            cand_space_outs: List[Optional[object]] = []
            for seq in cand_seqs:
                full_ids = torch.cat(
                    [prompt_ids, torch.tensor([seq], dtype=torch.long, device=device)],
                    dim=1,
                )
                cand_teacher_outs.append(model(input_ids=full_ids, output_hidden_states=True, use_cache=False))
                if is_numeric_target and dot_token_id is not None:
                    dot_ids_t = torch.cat([full_ids, torch.tensor([[dot_token_id]], dtype=torch.long, device=device)], dim=1)
                    cand_dot_outs.append(model(input_ids=dot_ids_t, output_hidden_states=True, use_cache=False))
                else:
                    cand_dot_outs.append(None)
                if is_numeric_target and comma_token_id is not None:
                    comma_ids_t = torch.cat([full_ids, torch.tensor([[comma_token_id]], dtype=torch.long, device=device)], dim=1)
                    cand_comma_outs.append(model(input_ids=comma_ids_t, output_hidden_states=True, use_cache=False))
                else:
                    cand_comma_outs.append(None)
                if is_numeric_target and space_token_id is not None:
                    space_ids_t = torch.cat([full_ids, torch.tensor([[space_token_id]], dtype=torch.long, device=device)], dim=1)
                    cand_space_outs.append(model(input_ids=space_ids_t, output_hidden_states=True, use_cache=False))
                else:
                    cand_space_outs.append(None)

            final_logits = out.logits[0, -1].float()
            if not torch.isfinite(final_logits).all():
                raise FloatingPointError(f"Non-finite final logits on prompt: {prompt}")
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
                if not (np.isfinite(kl_r) and np.isfinite(kl_t)):
                    raise FloatingPointError(f"Non-finite KL at layer {l_idx} on prompt: {prompt}")
                raw_kl[l_idx] += kl_r
                tuned_kl[l_idx] += kl_t
                if l_idx == n_layers - 1:
                    max_final_kl = max(max_final_kl, abs(kl_r), abs(kl_t))

                p_r, em_r, dec_r = _score_complete_answer_at_layer(
                    model, tokenizer, prompt_ids, cand_seqs, cand_teacher_outs, cand_dot_outs,
                    cand_comma_outs, cand_space_outs, l_idx, n_layers, final_norm, lm_head,
                    None, model_dtype, logits_raw, eos_ids, active_boundary_mask,
                    is_numeric_target, masks,
                )
                p_t, em_t, dec_t = _score_complete_answer_at_layer(
                    model, tokenizer, prompt_ids, cand_seqs, cand_teacher_outs, cand_dot_outs,
                    cand_comma_outs, cand_space_outs, l_idx, n_layers, final_norm, lm_head,
                    tuned_lens, model_dtype, logits_t, eos_ids, active_boundary_mask,
                    is_numeric_target, masks,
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
        "numeric_boundary_prob_note": (
            "Approximate lower bound for numeric targets: exact for non-whitespace boundaries plus "
            "'.', ',', and single-space (' ') lookahead; multi-space/tab tokens excluded from probability "
            "mass to avoid O(239) extra forward passes. Greedy exact match handles arbitrary multi-space/tab."
        ),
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

    eos_ids = _get_eos_token_ids(model, tokenizer)
    generations: Dict[str, Dict[str, str]] = {}
    for label, prompt in SIMULATED_EARLY_EXIT_PROMPTS:
        generations[label] = {"prompt": prompt}
        for depth in exit_depths:
            ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
            gen_new: List[int] = []
            for _ in range(max_new_tokens):
                out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
                if depth == n_layers:
                    next_logits = out.logits[0, -1]
                else:
                    h_d = out.hidden_states[depth][0, -1]
                    h_t = tuned_lens(h_d.float().unsqueeze(0), depth - 1).to(model_dtype)
                    next_logits = _project_intermediate(h_t, final_norm, lm_head)[0]
                if not torch.isfinite(next_logits).all():
                    raise FloatingPointError(f"Non-finite simulated early-exit logits at depth {depth}")
                next_tok_id = int(torch.argmax(next_logits).item())
                if next_tok_id in eos_ids:
                    break
                gen_new.append(next_tok_id)
                ids = torch.cat([ids, torch.tensor([[next_tok_id]], dtype=torch.long, device=device)], dim=1)
            completion = tokenizer.decode(gen_new, skip_special_tokens=True)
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
                if not torch.isfinite(shift_logits).all():
                    raise FloatingPointError("Non-finite logits during real-3B NLL evaluation")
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
        json.dump(exp1_results, f, indent=2, allow_nan=False)

    plot_exp1_results(exp1_results, out_path)

    del tuned_lens, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Exp 1] Complete! Saved results & plots to {out_path}")
    return exp1_results
