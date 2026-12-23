"""Track 1C-v2: Syntactically padded balanced speakers with tied embeddings,
6L ALL-ALiBi Role-Split / QK-tied attention, RMS residuals, and decoupled paired optimization.

Pure autoregressive next-token cross-entropy only (no distractor labels,
no explicit word-equality feature).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from curriculum import padded_speakers as ps
from . import track1_padded_speakers as t1c
from .network import unit
from .progression import RUNS, write_json
from .track1_binding import ALL_HEADS, ODD_HEADS, READ_SCALE, Track1LM, verify_model_constraints

OUT = RUNS / 'track1' / 'padded_speakers_v2'
STEPS = 6000
WARMUP = 250
PEAK_LR = 0.004
MAX_LEN = 64
GROUPS_PER_STEP = 8
PROSE_PER_STEP = 4
QA_WEIGHT = 2.0

ARMS = (
    't1c_v2_signed_alibi_tied',
    't1c_v2_semi_alibi_tied',
    't1c_v2_nonneg_qk_tied',
    't1c_v2_semi_alibi_untied',
)


class TiedTrack1LM(Track1LM):
    """Track1LM variant supporting tied input/output embeddings for zero-shot copying."""

    def __init__(self, *args, tied_emb: bool = True, **kwargs):
        self.tied_emb = tied_emb
        super().__init__(*args, **kwargs)
        if self.tied_emb:
            # Remove separate readout matrix so embedding is genuinely shared.
            del self.read

    def constrain(self) -> None:
        with torch.no_grad():
            if self.strict:
                from .phase0_model import columns
                columns(self.embedding.T)
                if not self.tied_emb:
                    columns(self.read)
                self.bias.clamp_(min=0.0)
                self.temperature.clamp_(0.25, 5.0)
            for layer in self.layers:
                layer.constrain()

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        if self.tied_emb:
            if self.strict:
                return (READ_SCALE * self.temperature * unit(state)) @ self.embedding.T + self.bias
            return READ_SCALE * (unit(state) @ unit(self.embedding).T) + self.bias
        return super().logits(state)


def build_arm(arm: str, seed: int) -> tuple[TiedTrack1LM, dict]:
    if arm not in ARMS:
        raise ValueError(f'Unknown Track 1C-v2 arm: {arm}')
    torch.manual_seed(seed)
    vocab = len(ps.VOCAB)
    meta = dict(
        arm=arm, seed=seed, dim=64, layers=6, heads=4, peak_lr=PEAK_LR,
        strict=False, semi=False, smoothing=0.0, tied_emb=True,
        qa_weight=QA_WEIGHT, groups_per_step=GROUPS_PER_STEP, prose_per_step=PROSE_PER_STEP,
    )

    if arm == 't1c_v2_signed_alibi_tied':
        net = TiedTrack1LM(
            arm, vocab, dim=64, layers=6, heads=4, length=MAX_LEN,
            strict=False, semi=False, tied=ODD_HEADS, strict_past=ODD_HEADS,
            attn_mode='all_alibi', residual_mode='rms', tied_emb=True,
        )
        meta.update(attn_mode='all_alibi', tied_heads=list(ODD_HEADS))
    elif arm == 't1c_v2_semi_alibi_tied':
        net = TiedTrack1LM(
            arm, vocab, dim=64, layers=6, heads=4, length=MAX_LEN,
            strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
            attn_mode='all_alibi', residual_mode='rms', tied_emb=True,
        )
        meta.update(semi=True, attn_mode='all_alibi', tied_heads=list(ODD_HEADS))
    elif arm == 't1c_v2_nonneg_qk_tied':
        net = TiedTrack1LM(
            arm, vocab, dim=64, layers=6, heads=4, length=MAX_LEN,
            strict=True, semi=False, tied=ALL_HEADS, strict_past=ODD_HEADS,
            tied_emb=True,
        )
        meta.update(strict=True, smoothing=0.03, attn_mode='nonneg_alibi_qk_all',
                    tied_heads=list(ALL_HEADS))
    elif arm == 't1c_v2_semi_alibi_untied':
        net = TiedTrack1LM(
            arm, vocab, dim=64, layers=6, heads=4, length=MAX_LEN,
            strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
            attn_mode='all_alibi', residual_mode='rms', tied_emb=False,
        )
        meta.update(semi=True, tied_emb=False, attn_mode='all_alibi', tied_heads=list(ODD_HEADS))
    else:
        raise ValueError(arm)

    meta['parameters'] = sum(p.numel() for p in net.parameters())
    return net, meta


def lr_at(step: int, total: int, peak_lr: float = PEAK_LR) -> float:
    warmup = min(WARMUP, max(1, total // 10))
    progress = max(0, step - warmup) / max(1, total - warmup)
    return peak_lr * min(1.0, step / warmup) * (0.55 + 0.45 * math.cos(math.pi * progress))


def decoupled_step(net: TiedTrack1LM, opt: torch.optim.Optimizer,
                   qa_items: list[dict], prose_items: list[dict],
                   smoothing: float = 0.0, qa_weight: float = QA_WEIGHT) -> tuple[float, float, bool, bool]:
    # 1) Prose / story prompt loss, clipped independently to norm 1.0.
    opt.zero_grad(set_to_none=True)
    xp, yp = t1c.collate(qa_items + prose_items, answer_only=False)
    for r, it in enumerate(qa_items):
        yp[r, it['answer_start']:] = -100
    vp = yp != -100
    lp = net.logits(net.encode(xp)[0][-1][vp])
    loss_prose = F.cross_entropy(lp, yp[vp], label_smoothing=smoothing)
    loss_prose.backward()
    gn_p = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
    grads_prose = [p.grad.detach().clone() if p.grad is not None else None for p in net.parameters()]

    # 2) Paired counterfactual QA answer-span loss, clipped independently to norm 1.0.
    opt.zero_grad(set_to_none=True)
    xq, yq = t1c.collate(qa_items, answer_only=True)
    vq = yq != -100
    lq = net.logits(net.encode(xq)[0][-1][vq])
    loss_qa = F.cross_entropy(lq, yq[vq], label_smoothing=smoothing)
    loss_qa.backward()
    gn_q = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))

    # 3) Combine g = g_prose + qa_weight * g_qa, clip combined norm to 1.5, step & constrain.
    for p, gp in zip(net.parameters(), grads_prose):
        if p.grad is None:
            p.grad = gp
        elif gp is not None:
            p.grad.mul_(qa_weight).add_(gp)
        else:
            p.grad.mul_(qa_weight)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
    opt.step()
    net.constrain()
    return float(loss_prose.item()), float(loss_qa.item()), gn_p > 1.0, gn_q > 1.0


def run_arm(arm: str, seed: int, steps: int = STEPS) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / f'{arm}_s{seed}.json'
    pt_path = OUT / f'{arm}_s{seed}.pt'
    if res_path.exists() and json.loads(res_path.read_text()).get('steps') == steps:
        print(f'[skip] {arm} s{seed}', flush=True)
        return json.loads(res_path.read_text())

    ds = ps.build_dataset(ps.SEED)
    net, meta = build_arm(arm, seed)
    opt = torch.optim.AdamW(net.parameters(), lr=meta['peak_lr'], betas=(0.9, 0.95), weight_decay=0.01)

    rng = random.Random(seed + 4242)
    groups = list(ds['train_groups'])
    prose = list(ds['prose_seqs'])
    rng.shuffle(groups)
    rng.shuffle(prose)
    g_cur, p_cur = 0, 0

    history = []
    half_scores = None
    start = time.monotonic()
    lp_sum = lq_sum = 0.0
    n_log = prose_clips = qa_clips = 0
    half_step = steps // 2

    for step in range(1, steps + 1):
        lr = lr_at(step, steps, meta['peak_lr'])
        opt.param_groups[0]['lr'] = lr
        if g_cur + GROUPS_PER_STEP > len(groups):
            rng.shuffle(groups)
            g_cur = 0
        if p_cur + PROSE_PER_STEP > len(prose):
            rng.shuffle(prose)
            p_cur = 0
        qa_items = [r for g in groups[g_cur:g_cur + GROUPS_PER_STEP] for r in g]
        prose_items = prose[p_cur:p_cur + PROSE_PER_STEP]
        g_cur += GROUPS_PER_STEP
        p_cur += PROSE_PER_STEP

        lp_val, lq_val, pc, qc = decoupled_step(
            net, opt, qa_items, prose_items, smoothing=meta['smoothing'], qa_weight=QA_WEIGHT
        )
        lp_sum += lp_val
        lq_sum += lq_val
        prose_clips += int(pc)
        qa_clips += int(qc)
        n_log += 1

        if step in (1, 500, 1000, 2000, half_step, 4000, 5000, steps):
            rec = dict(
                step=step,
                prose_ce=round(lp_sum / n_log, 4),
                qa_ce=round(lq_sum / n_log, 4),
                lr=round(lr, 6),
                seconds=round(time.monotonic() - start, 2),
            )
            history.append(rec)
            print(f'[{arm} s{seed}] step={step} p_ce={rec["prose_ce"]:.4f} '
                  f'q_ce={rec["qa_ce"]:.4f} t={rec["seconds"]}s', flush=True)
            lp_sum = lq_sum = 0.0
            n_log = 0

        if step == half_step and steps >= 1000:
            half_scores = t1c.evaluate_slices(net, ds['eval_slices'], meta['strict'])
            net.train()
            print(f'[{arm} s{seed}] HALF fam={half_scores["familiar_padded"]["whole_groups"]}/400 '
                  f'new={half_scores["new_names_padded"]["whole_groups"]}/400 '
                  f'ood={half_scores["ood_padding"]["whole_groups"]}/400 '
                  f'nonce={half_scores["nonce_binding"]["whole_groups"]}/400', flush=True)

    verify_model_constraints(net, meta['strict'], meta['semi'])
    scores = t1c.evaluate_slices(net, ds['eval_slices'], meta['strict'])
    elapsed = round(time.monotonic() - start, 2)
    out_obj = dict(
        meta=meta,
        steps=steps,
        elapsed_seconds=elapsed,
        prose_clip_rate=round(prose_clips / steps, 4),
        qa_clip_rate=round(qa_clips / steps, 4),
        history=history,
        half=half_scores,
        scores=scores,
        torch=str(torch.__version__),
    )
    torch.save(dict(meta=meta, weights=net.state_dict()), pt_path)
    write_json(res_path, out_obj)
    print(f'[DONE {arm} s{seed}] '
          f'fam={scores["familiar_padded"]["whole_groups"]}/400 '
          f'new={scores["new_names_padded"]["whole_groups"]}/400 '
          f'ood={scores["ood_padding"]["whole_groups"]}/400 '
          f'nonce={scores["nonce_binding"]["whole_groups"]}/400 '
          f't={elapsed}s', flush=True)
    return out_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--steps', type=int, default=STEPS)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run_arm(args.arm, args.seed, args.steps)


if __name__ == '__main__':
    main()
