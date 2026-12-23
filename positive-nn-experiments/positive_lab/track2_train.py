"""Track 2 head-to-head training & full diagnostic scorecard on corpus_v3.

Evaluates:
  - Overall, Prose (stories), and Exercise Val PPL
  - Per-domain NLL (domain_drone, domain_culinary, domain_astronomy)
  - Representational health: L6 effective rank, top-1 energy, silent MLP units, effective units
  - Deep attention utility: ΔCE after replacing L2-6 attention updates with training means
  - Counterfactual exact & complete-family accuracy: binding (4-prompt), belief (4-scene), cognitive_core (2-prompt)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import random
import time

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from curriculum import corpus_v3 as c3
from . import phase0_health as health
from . import track2_architectures as t2a
from .gpu_utils import configure_runtime, model_device, resolve_device, save_checkpoint
from .network import rms
from .progression import RUNS, write_json
from .track1c_crack import TiedTrack1LM

OUT = RUNS / 'track2'
BATCH = 48
STEPS = 2200
WARMUP = 180
PEAK_LR = 0.004


def collate_records(batch: list[tuple[dict, list[int]]], device: torch.device | None = None):
    max_t = max(len(ids) for _, ids in batch)
    bsz = len(batch)
    x = torch.full((bsz, max_t), c3.PAD, dtype=torch.long)
    y = torch.full((bsz, max_t), -100, dtype=torch.long)
    for r, (_, ids) in enumerate(batch):
        L = len(ids)
        x[r, 0] = c3.BOS
        if L > 1:
            x[r, 1:L] = torch.tensor(ids[:-1], dtype=torch.long)
        y[r, :L] = torch.tensor(ids, dtype=torch.long)
    if device is not None:
        return x.to(device), y.to(device)
    return x, y


def encode_with_means(net, ids: torch.Tensor, means: dict | None = None):
    """Unified encode supporting optional attention mean-replacement on layers 1..L-1."""
    if not isinstance(net, TiedTrack1LM):
        return net.encode(ids, means=means)
    t = ids.size(1)
    x = rms(net.embedding[ids]) if (net.strict or net.residual_mode == 'rms') else net.embedding[ids]
    states, traces = [], []
    for i, layer in enumerate(net.layers):
        if net.strict:
            # Strict PGD TiedTrack1LM path: replicate block forward with optional mean replacement.
            n, tt, d = x.shape
            def split(y): return y.view(n, tt, layer.heads, d // layer.heads).transpose(1, 2)
            def merge(y): return y.transpose(1, 2).reshape(n, tt, d)
            from .network import unit
            q = unit(split(x @ layer.q))
            k = unit(split(x @ layer.k))
            a = (12.0 * (q @ k.transpose(-2, -1))).exp() * net.prior[:, :tt, :tt]
            a = a / a.sum(-1, keepdim=True)
            delta = merge(a @ split(x @ layer.v)) @ layer.o
            update = layer.att_gate * rms(delta)
            if means is not None and i in means:
                update = means[i].expand_as(x)
            u = rms(x + update)
            z = unit(u) @ layer.up
            groups = z.reshape(n, tt, -1, 8).square().square()
            h = (groups / (0.125 ** 4 + groups.sum(-1, keepdim=True))).reshape_as(z)
            y_out = u + layer.mlp_gate * rms(h @ layer.up.T)
            y_out = rms(y_out.square() / (0.15 + y_out))
            x = y_out
            traces.append((h, a, update, y_out, u, z))
        else:
            x_norm = layer.norm1(x)
            update, attn = layer._head_attention(x_norm, net.rope_cos, net.rope_sin, net.alibi, capture_attn=False)
            if means is not None and i in means:
                update = means[i].expand_as(x)
            u = rms(x + 0.5 * rms(update))
            z = u @ layer.up
            h = F.relu(z)
            y_out = rms(u + 0.35 * rms(h @ layer.down))
            x = y_out
            traces.append((h, attn, update, y_out, u, z))
        states.append(x)
    return states, traces


@torch.inference_mode()
def evaluate_full(net, train_cal_batches, val_recs, tok: Tokenizer, strict: bool,
                  seen_tok_ids: set[int] | None = None) -> dict:
    net.eval()
    dev = model_device(net)
    seen_mask = None
    if seen_tok_ids is not None:
        seen_mask = torch.zeros(net.vocab, dtype=torch.bool, device=dev)
        for tid in seen_tok_ids:
            if 0 <= tid < net.vocab:
                seen_mask[tid] = True

    # 1) Fit attention update means on calibration training batches.
    sums = {}
    n_cal = 0
    for bx, by in train_cal_batches:
        bx = bx.to(dev)
        by = by.to(dev)
        valid = by != -100
        _, traces = encode_with_means(net, bx)
        for i in range(1, len(net.layers)):
            t_up = traces[i][2][valid].double().sum(0)
            sums[i] = sums.get(i, torch.zeros_like(t_up)) + t_up
        n_cal += int(valid.sum())
    means = {i: (s / n_cal).float() for i, s in sums.items()}

    # 2) Compute per-source CE, ablated CE (L2-L6), L6 rank, top-1 energy, dead & effective MLP units.
    src_loss = defaultdict(float)
    src_toks = defaultdict(int)
    total_ce = total_abl_ce = 0.0
    total_toks = 0
    seen_ce = unseen_ce = 0.0
    seen_toks = unseen_toks = 0
    state_gram = None
    state_sum = None
    state_n = 0
    diff_gram = None
    d_rail = getattr(net, 'd_rail', None)
    silent_sum = None
    eff_units_sum = 0.0
    eff_units_n = 0

    for start in range(0, len(val_recs), 64):
        chunk = val_recs[start:start + 64]
        bx, by = collate_records(chunk, device=dev)
        states, traces = encode_with_means(net, bx)
        valid = by != -100
        logits = net.logits(states[-1])
        if not torch.isfinite(logits).all():
            raise ValueError('Nonfinite logits in Track 2 eval')
        if strict and float(logits.min()) < 0.0:
            raise ValueError('Negative logits in strict Track 2 eval')
        per_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by.reshape(-1),
                                  ignore_index=-100, reduction='none').reshape_as(by)
        for r_idx, (rec, ids) in enumerate(chunk):
            L = len(ids)
            s_ce = float(per_tok[r_idx, :L].sum())
            src_loss[rec['source']] += s_ce
            src_toks[rec['source']] += L
            total_ce += s_ce
            total_toks += L
        if seen_mask is not None:
            by_v = by[valid]
            pt_v = per_tok[valid]
            is_seen = seen_mask[by_v]
            seen_ce += float(pt_v[is_seen].sum())
            seen_toks += int(is_seen.sum())
            unseen_ce += float(pt_v[~is_seen].sum())
            unseen_toks += int((~is_seen).sum())

        # Final-layer state Gram, mean, and opponent-difference Gram (valid tokens).
        st = states[-1][valid].double()
        g = st.T @ st
        state_gram = g if state_gram is None else state_gram + g
        ss = st.sum(0)
        state_sum = ss if state_sum is None else state_sum + ss
        state_n += int(st.size(0))
        if d_rail is not None:
            d_vec = st[:, :d_rail] - st[:, d_rail:]
            dg = d_vec.T @ d_vec
            diff_gram = dg if diff_gram is None else diff_gram + dg

        # MLP health across all layers.
        if silent_sum is None:
            silent_sum = [torch.zeros(traces[i][0].size(-1), dtype=torch.bool, device=dev) for i in range(len(net.layers))]
        for i in range(len(net.layers)):
            h_v = traces[i][0][valid]
            silent_sum[i] |= (h_v > 1e-6).any(dim=0)
            if i == len(net.layers) - 1:
                p = h_v.double().clamp_min(0.0)
                row_sum = p.sum(-1, keepdim=True)
                ok = row_sum.squeeze(-1) > 1e-9
                if ok.any():
                    q = p[ok] / row_sum[ok]
                    eff = (-torch.xlogy(q, q).sum(-1)).exp()
                    eff_units_sum += float(eff.sum())
                    eff_units_n += int(ok.sum())

        # Deep attention ablation CE (L2..L6).
        st_abl, _ = encode_with_means(net, bx, means=means)
        lg_abl = net.logits(st_abl[-1][valid])
        total_abl_ce += float(F.cross_entropy(lg_abl, by[valid], reduction='sum'))

    geom = health.geometry(state_gram.cpu())
    mean_st = state_sum / max(1, state_n)
    cov = state_gram - torch.outer(mean_st, mean_st) * state_n
    cen_geom = health.geometry(cov.cpu())
    diff_geom = health.geometry(diff_gram.cpu()) if diff_gram is not None else None
    dead_by_layer = [int((~s).sum()) for s in silent_sum]
    dead_layers = sum(1 for i, d in enumerate(dead_by_layer) if d == int(silent_sum[i].numel()))

    def ppl_of(sources):
        num = sum(src_loss[s] for s in sources)
        den = sum(src_toks[s] for s in sources)
        return round(math.exp(num / max(1, den)), 3)

    def nll_of(source):
        return round(src_loss[source] / max(1, src_toks[source]), 4)

    all_sources = list(src_toks.keys())
    ex_sources = [s for s in all_sources if s in ('binding', 'belief', 'cognitive_core', 'math_skills')]

    # 3) Counterfactual greedy exact & whole-family probes on validation split.
    probes = {}
    for target_src in ('binding', 'belief', 'cognitive_core'):
        fams = defaultdict(list)
        for rec, ids in val_recs:
            if rec['source'] == target_src and rec['prompt']:
                fams[rec['family_id']].append((rec, ids))
        # Evaluate up to 80 complete families per task for fast, crisp stats.
        fam_items = sorted(fams.items())[:80]
        flat = [(r, ids) for _, fl in fam_items for r, ids in fl]
        hits_by_fam = defaultdict(list)
        for s0 in range(0, len(flat), 64):
            chunk = flat[s0:s0 + 64]
            # Greedy decode answer span right after prompt.
            max_ans = max(len(ids) - r['answer_start_tok'] for r, ids in chunk)
            max_p = max(r['answer_start_tok'] for r, _ in chunk)
            buf = torch.full((len(chunk), max_p + 1 + max_ans), c3.PAD, dtype=torch.long, device=dev)
            p_lens = []
            for idx_r, (r, ids) in enumerate(chunk):
                plen = r['answer_start_tok']
                buf[idx_r, 0] = c3.BOS
                buf[idx_r, 1:1 + plen] = torch.tensor(ids[:plen], dtype=torch.long, device=dev)
                p_lens.append(1 + plen)
            p_lens_t = torch.tensor(p_lens, dtype=torch.long, device=dev)
            idx_t = torch.arange(len(chunk), device=dev)
            preds = torch.full((len(chunk), max_ans), c3.PAD, dtype=torch.long, device=dev)
            max_p_len = max(p_lens)
            for k in range(max_ans):
                lens_t = p_lens_t + k
                st_k, _ = encode_with_means(net, buf[:, :max_p_len + k])
                nxt = net.logits(st_k[-1][idx_t, lens_t - 1]).argmax(-1)
                preds[:, k] = nxt
                buf[idx_t, lens_t] = nxt
            preds_cpu = preds.cpu().tolist()
            for idx_r, (r, ids) in enumerate(chunk):
                ans_true = ids[r['answer_start_tok']:]
                ans_pred = preds_cpu[idx_r][:len(ans_true)]
                hits_by_fam[r['family_id']].append(ans_pred == list(ans_true))
        whole = sum(1 for v in hits_by_fam.values() if all(v))
        exact = sum(sum(v) for v in hits_by_fam.values())
        tot_p = sum(len(v) for v in hits_by_fam.values())
        probes[target_src] = dict(
            families=len(hits_by_fam),
            whole_families=whole,
            whole_rate=round(whole / max(1, len(hits_by_fam)), 4),
            prompts=tot_p,
            exact=exact,
            exact_rate=round(exact / max(1, tot_p), 4),
        )

    return dict(
        overall_ppl=round(math.exp(total_ce / max(1, total_toks)), 3),
        seen_tok_ppl=round(math.exp(seen_ce / max(1, seen_toks)), 3) if seen_toks > 0 else None,
        seen_tok_nll=round(seen_ce / max(1, seen_toks), 4) if seen_toks > 0 else None,
        unseen_tok_count=unseen_toks if seen_mask is not None else None,
        unseen_tok_nll=round(unseen_ce / max(1, unseen_toks), 4) if unseen_toks > 0 else None,
        prose_ppl=ppl_of(['stories']),
        exercise_ppl=ppl_of(ex_sources),
        overall_nll=round(total_ce / max(1, total_toks), 4),
        attention_delta_ce=round((total_abl_ce - total_ce) / max(1, total_toks), 4),
        domain_drone_nll=nll_of('domain_drone'),
        domain_culinary_nll=nll_of('domain_culinary'),
        domain_astronomy_nll=nll_of('domain_astronomy'),
        source_nll={s: nll_of(s) for s in sorted(src_toks)},
        l6_rank=round(geom['rank'], 3),
        top1_energy=round(geom['top_energy'], 4),
        l6_centered_rank=round(cen_geom['rank'], 3),
        l6_centered_top1=round(cen_geom['top_energy'], 4),
        l6_diff_rank=round(diff_geom['rank'], 3) if diff_geom is not None else None,
        l6_diff_top1=round(diff_geom['top_energy'], 4) if diff_geom is not None else None,
        dead_by_layer=dead_by_layer,
        dead_layers=dead_layers,
        eff_units_last=round(eff_units_sum / max(1, eff_units_n), 2),
        probes=probes,
    )


def run_arm(arm: str, seed: int, steps: int = STEPS, smoothing: float | None = None,
            device: str = 'auto') -> dict:
    dev = resolve_device(device)
    configure_runtime(dev)
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / f'{arm}_s{seed}.json'
    pt_path = OUT / f'{arm}_s{seed}.pt'
    if res_path.exists() and json.loads(res_path.read_text()).get('steps') == steps:
        print(f'[skip] {arm} s{seed}', flush=True)
        return json.loads(res_path.read_text())

    tok = Tokenizer.from_file(str(c3.DATA / 'tokenizer.json'))
    train_recs = c3.load_stage_records('train', (1, 2, 3, 4))
    val_recs = c3.load_stage_records('val', (1, 2, 3, 4))
    seen_tok_ids = {tid for _, ids in train_recs for tid in ids}
    rng = random.Random(seed + 303)
    rng.shuffle(train_recs)

    net, meta = t2a.build_arm(arm, seed, vocab=c3.VOCAB, length=c3.MAX_SEQ, layers=6)
    net.to(dev)
    meta['device'] = str(dev)
    if smoothing is None:
        smoothing = float(meta.get('smoothing', 0.0))
    meta['smoothing'] = smoothing
    opt = torch.optim.AdamW(net.parameters(), lr=PEAK_LR, betas=(0.9, 0.95), weight_decay=0.01)

    cal_batches = [collate_records(train_recs[i:i + 48]) for i in range(0, min(len(train_recs), 48 * 8), 48)]
    cursor = 0
    history = []
    start = time.monotonic()
    ls_sum = 0.0
    n_log = 0
    toks_seen = 0

    for step in range(1, steps + 1):
        if cursor + BATCH > len(train_recs):
            rng.shuffle(train_recs)
            cursor = 0
        chunk = train_recs[cursor:cursor + BATCH]
        cursor += BATCH
        bx, by = collate_records(chunk, device=dev)

        warmup = min(WARMUP, max(1, steps // 10))
        prog = max(0, step - warmup) / max(1, steps - warmup)
        lr = PEAK_LR * min(1.0, step / warmup) * (0.55 + 0.45 * math.cos(math.pi * prog))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        valid = by != -100
        logits = net.logits(net.encode(bx)[0][-1][valid])
        loss = F.cross_entropy(logits, by[valid], label_smoothing=smoothing)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        net.constrain()

        ls_sum += float(loss.item())
        toks_seen += int(valid.sum())
        n_log += 1
        if step in (1, 100, 500, 1000, 1500, 2000, steps):
            rec = dict(step=step, ce=round(ls_sum / n_log, 4), lr=round(lr, 6),
                       tokens=toks_seen, seconds=round(time.monotonic() - start, 2))
            history.append(rec)
            print(f'[{arm} s{seed}] step={step} ce={rec["ce"]:.4f} tok={toks_seen:,} t={rec["seconds"]}s', flush=True)
            ls_sum = 0.0
            n_log = 0

    t2a.assert_effective_nonneg(net)
    eval_res = evaluate_full(net, cal_batches, val_recs, tok, meta['strict'], seen_tok_ids=seen_tok_ids)
    elapsed = round(time.monotonic() - start, 2)
    out_obj = dict(
        meta=meta,
        steps=steps,
        batch_size=BATCH,
        smoothing=smoothing,
        tokens_seen=toks_seen,
        elapsed_seconds=elapsed,
        history=history,
        eval=eval_res,
        torch=str(torch.__version__),
    )
    save_checkpoint(pt_path, meta, net)
    write_json(res_path, out_obj)
    print(f'[DONE {arm} s{seed}] ppl={eval_res["overall_ppl"]} seen_ppl={eval_res["seen_tok_ppl"]} '
          f'unseen={eval_res["unseen_tok_count"]} prose={eval_res["prose_ppl"]} '
          f'rank={eval_res["l6_rank"]} top1={eval_res["top1_energy"]:.3f} '
          f'dCE={eval_res["attention_delta_ce"]:+.3f} drone={eval_res["domain_drone_nll"]} '
          f'bind={eval_res["probes"]["binding"]["whole_families"]}/{eval_res["probes"]["binding"]["families"]} '
          f't={elapsed}s', flush=True)
    return out_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=t2a.ARMS, required=True)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--smoothing', type=float, default=None)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    run_arm(args.arm, args.seed, args.steps, smoothing=args.smoothing, device=args.device)


if __name__ == '__main__':
    main()
