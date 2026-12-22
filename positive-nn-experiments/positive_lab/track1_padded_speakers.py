"""Track 1C: Syntactically padded balanced speakers without any explicit word-equality feature.

Compares ordinary next-token loss ('ord') vs. paired-family minibatches with
decoupled prose/QA gradient clipping ('paired') across Signed, Semi-Nonnegative
Role-Split (4L & 8L), and Strictly Nonnegative Role-Split (4L).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
from torch.nn import functional as F

from curriculum import padded_speakers as ps
from . import phase0_health as health
from .progression import RUNS, write_json
from .track1_binding import ODD_HEADS, Track1LM, verify_model_constraints

OUT = RUNS / 'track1' / 'padded_speakers'
STEPS = 3000
BATCH_SIZE = 18
WARMUP = 200
MAX_LEN = 64

ARMS = (
    'p1c_signed_4L_ord',
    'p1c_signed_4L_paired',
    'p1c_semi_rolesplit_4L_ord',
    'p1c_semi_rolesplit_4L_paired',
    'p1c_nonneg_rolesplit_4L_paired',
    'p1c_semi_rolesplit_8L_paired',
)


def build_arm(arm: str, seed: int):
    if arm not in ARMS:
        raise ValueError(f'Unknown Track 1C arm: {arm}')
    torch.manual_seed(seed)
    vocab = len(ps.VOCAB)
    meta = dict(arm=arm, seed=seed, dim=64, heads=4, peak_lr=0.003,
                strict=False, semi=False, smoothing=0.0, qa_weight=4.0,
                regime='paired' if arm.endswith('_paired') else 'ord')

    if arm.startswith('p1c_signed_4L_'):
        net = Track1LM(arm, vocab, dim=64, layers=4, heads=4, length=MAX_LEN,
                       strict=False, semi=False, tied=(), strict_past=(),
                       attn_mode='rope', residual_mode='std')
        meta.update(layers=4, attn_mode='rope', residual_mode='std')
    elif arm.startswith('p1c_semi_rolesplit_4L_'):
        net = Track1LM(arm, vocab, dim=64, layers=4, heads=4, length=MAX_LEN,
                       strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                       attn_mode='hybrid_rope_alibi', residual_mode='rms')
        meta.update(layers=4, semi=True, attn_mode='hybrid_rope_alibi', residual_mode='rms',
                    tied_heads=list(ODD_HEADS))
    elif arm == 'p1c_nonneg_rolesplit_4L_paired':
        net = Track1LM(arm, vocab, dim=64, layers=4, heads=4, length=MAX_LEN,
                       strict=True, tied=ODD_HEADS, strict_past=ODD_HEADS)
        meta.update(layers=4, strict=True, smoothing=0.03, attn_mode='nonneg_rolesplit',
                    residual_mode='rms_nonneg', tied_heads=list(ODD_HEADS))
    elif arm == 'p1c_semi_rolesplit_8L_paired':
        net = Track1LM(arm, vocab, dim=64, layers=8, heads=4, length=MAX_LEN,
                       strict=False, semi=True, tied=ODD_HEADS, strict_past=ODD_HEADS,
                       attn_mode='hybrid_rope_alibi', residual_mode='rms')
        meta.update(layers=8, semi=True, attn_mode='hybrid_rope_alibi', residual_mode='rms',
                    tied_heads=list(ODD_HEADS))
    else:
        raise ValueError(arm)

    meta['parameters'] = sum(p.numel() for p in net.parameters())
    return net, meta


def collate(items: list[dict], answer_only: bool = False):
    max_t = max(len(it['full_x']) for it in items)
    bsz = len(items)
    x = torch.full((bsz, max_t), ps.PAD, dtype=torch.long)
    y = torch.full((bsz, max_t), -100, dtype=torch.long)
    for r, it in enumerate(items):
        fx = it['full_x']
        fy = it['full_y']
        L = len(fx)
        x[r, :L] = torch.tensor(fx, dtype=torch.long)
        if answer_only:
            s = it['answer_start']
            y[r, s:L] = torch.tensor(fy[s:L], dtype=torch.long)
        else:
            y[r, :L] = torch.tensor(fy, dtype=torch.long)
    return x, y


def lr_at(step: int, total: int, peak_lr: float) -> float:
    progress = max(0, step - WARMUP) / max(1, total - WARMUP)
    return peak_lr * min(1.0, step / WARMUP) * (0.55 + 0.45 * math.cos(math.pi * progress))


@torch.inference_mode()
def evaluate_slices(net, eval_slices: dict, strict: bool) -> dict:
    net.eval()
    results = {}
    for sname, groups in eval_slices.items():
        # Flatten prompts: each group has 4 prompts, each answer is exactly 3 tokens: [name, '.', <eos>].
        prompts = [rec for g in groups for rec in g]
        n_prompts = len(prompts)
        exact_hits = []
        role_hits = {'requester': [0, 0], 'declarative': [0, 0]}
        choice_hits = 0
        state_samples = []

        for start in range(0, n_prompts, 128):
            chunk = prompts[start:start + 128]
            max_p = max(len(r['prompt_ids']) for r in chunk)
            # Greedy 3-step decode from prompt_ids (checking exact match on [name, '.', <eos>]).
            seqs = [list(r['prompt_ids']) for r in chunk]
            # Pad left? No, track exact prompt length and decode step-by-step on active index.
            lengths = [len(s) for s in seqs]
            buf = torch.full((len(chunk), max_p + 3), ps.PAD, dtype=torch.long)
            for i, s in enumerate(seqs):
                buf[i, :len(s)] = torch.tensor(s, dtype=torch.long)

            preds = torch.empty((len(chunk), 3), dtype=torch.long)
            idx = torch.arange(len(chunk))
            for step_k in range(3):
                lens_t = torch.tensor([l + step_k for l in lengths])
                states, _ = net.encode(buf[:, :int(lens_t.max())])
                last = states[-1][idx, lens_t - 1]
                if step_k == 0 and start == 0:
                    state_samples.append(last.double())
                logits = net.logits(last)
                if strict and logits.min() < 0:
                    raise ValueError('Negative logits in strict eval')
                next_tok = logits.argmax(-1)
                preds[:, step_k] = next_tok
                if step_k == 0:
                    # Also check 2-way forced choice between correct name & distractor name.
                    corr_ids = torch.tensor([r['answer_ids'][0] for r in chunk])
                    alt_ids = torch.tensor([r['alt_ids'][0] for r in chunk])
                    choice_hits += int((logits[idx, corr_ids] > logits[idx, alt_ids]).sum())
                for i in range(len(chunk)):
                    buf[i, lengths[i] + step_k] = next_tok[i]

            targets = torch.tensor([r['answer_ids'] for r in chunk], dtype=torch.long)
            ok = (preds == targets).all(dim=1).tolist()
            exact_hits.extend(ok)
            for hit, r in zip(ok, chunk):
                role_hits[r['role']][0] += int(hit)
                role_hits[r['role']][1] += 1

        # Group-level complete accuracy (all 4 prompts right).
        whole = sum(all(exact_hits[i:i + 4]) for i in range(0, n_prompts, 4))
        both_q = sum(exact_hits[i] and exact_hits[i + 1] for i in range(0, n_prompts, 2))
        rec = dict(
            groups=len(groups),
            whole_groups=whole,
            whole_rate=round(whole / len(groups), 4),
            prompts=n_prompts,
            exact=sum(exact_hits),
            exact_rate=round(sum(exact_hits) / n_prompts, 4),
            both_questions=both_q,
            choice=choice_hits,
            choice_rate=round(choice_hits / n_prompts, 4),
            requester_acc=round(role_hits['requester'][0] / max(1, role_hits['requester'][1]), 4),
            declarative_acc=round(role_hits['declarative'][0] / max(1, role_hits['declarative'][1]), 4),
        )
        if state_samples:
            st = torch.cat(state_samples, dim=0)
            geom = health.geometry(st.T @ st)
            rec['rank'] = round(geom['rank'], 3)
            rec['top1_energy'] = round(geom['top_energy'], 4)
        results[sname] = rec
    return results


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

    rng = random.Random(seed + 9091)
    if meta['regime'] == 'ord':
        all_recs = [r for g in ds['train_groups'] for r in g] + ds['prose_seqs']
        rng.shuffle(all_recs)
        cursor = 0
    else:
        groups = list(ds['train_groups'])
        prose = list(ds['prose_seqs'])
        rng.shuffle(groups)
        rng.shuffle(prose)
        g_cur, p_cur = 0, 0

    history = []
    start = time.monotonic()
    ls_sum, n_log = 0.0, 0
    qa_clip_count, prose_clip_count = 0, 0

    for step in range(1, steps + 1):
        lr = lr_at(step, steps, meta['peak_lr'])
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)

        if meta['regime'] == 'ord':
            chunk = all_recs[cursor:cursor + BATCH_SIZE]
            if len(chunk) < BATCH_SIZE:
                rng.shuffle(all_recs)
                cursor = 0
                chunk = all_recs[:BATCH_SIZE]
            cursor += BATCH_SIZE
            x, y = collate(chunk, answer_only=False)
            valid = y != -100
            logits = net.logits(net.encode(x)[0][-1][valid])
            loss = F.cross_entropy(logits, y[valid], label_smoothing=meta['smoothing'])
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
            if gn > 1.0:
                prose_clip_count += 1
            opt.step()
            net.constrain()
            ls_sum += float(loss.item())
        else:
            # 4 complete counterfactual groups (16 QA sequences) + 2 neutral prose sequences = 18.
            if g_cur + 4 > len(groups):
                rng.shuffle(groups)
                g_cur = 0
            if p_cur + 2 > len(prose):
                rng.shuffle(prose)
                p_cur = 0
            qa_items = [r for g in groups[g_cur:g_cur + 4] for r in g]
            prose_items = prose[p_cur:p_cur + 2]
            g_cur += 4
            p_cur += 2

            # Separate backward + independent norm clipping so prose & QA never crush each other!
            xp, yp = collate(qa_items + prose_items, answer_only=False)
            # Zero out answer targets in prose loss so prose teaches story/context/neutral text cleanly.
            for r, it in enumerate(qa_items):
                yp[r, it['answer_start']:] = -100
            vp = yp != -100
            lp = net.logits(net.encode(xp)[0][-1][vp])
            loss_prose = F.cross_entropy(lp, yp[vp], label_smoothing=meta['smoothing'])
            loss_prose.backward()
            gn_p = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
            if gn_p > 1.0:
                prose_clip_count += 1
            grads_prose = [p.grad.detach().clone() if p.grad is not None else None for p in net.parameters()]

            opt.zero_grad(set_to_none=True)
            xq, yq = collate(qa_items, answer_only=True)
            vq = yq != -100
            lq = net.logits(net.encode(xq)[0][-1][vq])
            loss_qa = F.cross_entropy(lq, yq[vq], label_smoothing=meta['smoothing'])
            loss_qa.backward()
            gn_q = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
            if gn_q > 1.0:
                qa_clip_count += 1

            for p, gp in zip(net.parameters(), grads_prose):
                if p.grad is None:
                    p.grad = gp
                elif gp is not None:
                    p.grad.mul_(meta['qa_weight']).add_(gp)
                elif p.grad is not None:
                    p.grad.mul_(meta['qa_weight'])
            opt.step()
            net.constrain()
            ls_sum += float(loss_prose.item() + loss_qa.item())

        n_log += 1
        if step in (1, 250, 500, 1000, 1500, 2000, 2500, steps):
            rec = dict(step=step, loss=round(ls_sum / n_log, 4), lr=round(lr, 6),
                       seconds=round(time.monotonic() - start, 2))
            history.append(rec)
            print(f'[{arm} s{seed}] step={step} loss={rec["loss"]:.4f} t={rec["seconds"]}s', flush=True)
            ls_sum, n_log = 0.0, 0

    verify_model_constraints(net, meta['strict'], meta['semi'])
    scores = evaluate_slices(net, ds['eval_slices'], meta['strict'])
    elapsed = round(time.monotonic() - start, 2)
    out_obj = dict(
        meta=meta,
        steps=steps,
        elapsed_seconds=elapsed,
        prose_clip_rate=round(prose_clip_count / steps, 4),
        qa_clip_rate=round(qa_clip_count / steps, 4),
        history=history,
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


def aggregate_report() -> dict:
    records = [json.loads(p.read_text()) for p in sorted(OUT.glob('*.json')) if p.name != 'results.json']
    summary = dict(runs=records, count=len(records))
    write_json(OUT / 'results.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.report:
        summary = aggregate_report()
        print(f'Aggregated {summary["count"]} Track 1C runs into {OUT / "results.json"}')
        return
    if not args.arm:
        raise SystemExit('--arm or --report required')
    run_arm(args.arm, args.seed, args.steps)


if __name__ == '__main__':
    main()
