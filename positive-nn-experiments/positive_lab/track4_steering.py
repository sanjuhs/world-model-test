"""Track 4B: Purely additive nonnegative vector steering on belief labels inside 6L corpus_v3 LMs.

Extracts class prototypes strictly from train belief prompts, clamps >= 0 and unit-normalizes,
then injects +alpha * v_c with zero subtraction at the final prompt position on held-out val
belief scenes (measuring flip rate on non-c prompts and valid-label fluency vs random vector).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from curriculum import corpus_v3 as c3
from . import track2_architectures as t2a
from . import track2_train as t2t
from .gpu_utils import configure_runtime, model_device, resolve_device
from .network import rms, unit
from .progression import RUNS, write_json

OUT = RUNS / 'track4' / 'steering'
LABELS = ('truth', 'mistake', 'lie', 'unknown')


def apply_positive_steering(net, state: torch.Tensor, vec: torch.Tensor, alpha: float) -> torch.Tensor:
    """Zero-subtraction additive nonnegative steering preserving scale/dual-rail geometry."""
    if alpha == 0.0:
        return state
    if hasattr(net, 'd_rail'):
        d_r = net.d_rail
        sp, sn = state[..., :d_r], state[..., d_r:]
        vp, vn = vec[:d_r], vec[d_r:]
        sp2, sn2 = t2a._joint_rms(sp + alpha * vp, sn + alpha * vn)
        return torch.cat([sp2, sn2], dim=-1)
    return rms(state + alpha * vec)


@torch.inference_mode()
def _rms_norm_vec(net, v: torch.Tensor) -> torch.Tensor:
    if hasattr(net, 'd_rail'):
        d_r = net.d_rail
        vp, vn = t2a._joint_rms(v[:d_r].unsqueeze(0), v[d_r:].unsqueeze(0))
        return torch.cat([vp.squeeze(0), vn.squeeze(0)], dim=-1)
    return rms(v.unsqueeze(0)).squeeze(0)


@torch.inference_mode()
def extract_prototypes(net, train_recs, per_class: int = 32) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
    dev = model_device(net)
    by_cls = defaultdict(list)
    for r, ids in train_recs:
        if r['source'] == 'belief' and r['prompt']:
            lbl = r['role']
            if lbl in LABELS and len(by_cls[lbl]) < per_class:
                by_cls[lbl].append((r, ids))

    raw_means = {}
    for lbl in LABELS:
        vecs = []
        for s0 in range(0, len(by_cls[lbl]), 32):
            chunk = by_cls[lbl][s0:s0 + 32]
            bx, _ = t2t.collate_records(chunk, device=dev)
            states, _ = t2t.encode_with_means(net, bx)
            for idx_r, (r, _ids) in enumerate(chunk):
                plen = r['answer_start_tok']
                vecs.append(states[-1][idx_r, plen].double())
        raw_means[lbl] = torch.stack(vecs, 0).mean(0).clamp_min(0.0).float()

    protos_raw = {lbl: _rms_norm_vec(net, raw_means[lbl]) for lbl in LABELS}
    protos_excess = {}
    for lbl in LABELS:
        others = torch.stack([raw_means[o] for o in LABELS if o != lbl], 0).mean(0)
        ex = F.relu(raw_means[lbl] - others)
        if float(ex.norm()) < 1e-8:
            ex = raw_means[lbl]
        protos_excess[lbl] = _rms_norm_vec(net, ex)

    torch.manual_seed(4042)
    dim = next(iter(protos_raw.values())).numel()
    v_rand = _rms_norm_vec(net, torch.rand(dim).clamp_min(1e-6).to(dev))
    return protos_excess, protos_raw, v_rand


@torch.inference_mode()
def eval_steer(net, tok: Tokenizer, bel_val, vec: torch.Tensor, target_lbl: str, alpha: float, strict: bool) -> dict:
    dev = model_device(net)
    vec = vec.to(dev)
    valid_labels = {f'{l}.' for l in LABELS}
    flips = non_target = valid_hits = tot = 0
    for s0 in range(0, len(bel_val), 64):
        chunk = bel_val[s0:s0 + 64]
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
            st_k, _ = t2t.encode_with_means(net, buf[:, :max_p_len + k])
            last = st_k[-1][idx_t, lens_t - 1]
            if k == 0:
                last = apply_positive_steering(net, last, vec, alpha)
                if strict and float(last.min()) < 0.0:
                    raise ValueError('Negative steered state on strict model!')
            lg = net.logits(last)
            if strict and float(lg.min()) < 0.0:
                raise ValueError('Negative steered logits on strict model!')
            nxt = lg.argmax(-1)
            preds[:, k] = nxt
            buf[idx_t, lens_t] = nxt
        preds_cpu = preds.cpu().tolist()
        for idx_r, (r, ids) in enumerate(chunk):
            txt = tok.decode(preds_cpu[idx_r][:len(ids) - r['answer_start_tok']]).strip()
            tot += 1
            if txt in valid_labels:
                valid_hits += 1
            if r['role'] != target_lbl:
                non_target += 1
                if txt == f'{target_lbl}.':
                    flips += 1
    return dict(
        flip_rate=round(flips / max(1, non_target), 4),
        flips=flips,
        non_target=non_target,
        valid_label_rate=round(valid_hits / max(1, tot), 4),
    )


def _sweep(net, tok, bel_val, protos: dict[str, torch.Tensor], v_rand: torch.Tensor,
           alphas: list[float], strict: bool, tag: str, name: str) -> list[dict]:
    rows = []
    for alpha in alphas:
        by_target = {}
        for lbl in LABELS:
            st = eval_steer(net, tok, bel_val, protos[lbl], lbl, alpha, strict)
            rc = eval_steer(net, tok, bel_val, v_rand, lbl, alpha, strict)
            by_target[lbl] = dict(steered=st, random_control=rc)
        mean_flip = round(sum(by_target[l]['steered']['flip_rate'] for l in LABELS) / len(LABELS), 4)
        mean_rand = round(sum(by_target[l]['random_control']['flip_rate'] for l in LABELS) / len(LABELS), 4)
        mean_valid = round(sum(by_target[l]['steered']['valid_label_rate'] for l in LABELS) / len(LABELS), 4)
        rows.append(dict(alpha=alpha, mean_flip_rate=mean_flip, mean_random_flip=mean_rand, mean_valid_label_rate=mean_valid, targets=by_target))
        print(f'[STEER {name} {tag}] alpha={alpha:.2f} flip={mean_flip:.3f} rand={mean_rand:.3f} valid={mean_valid:.3f}', flush=True)
    return rows


def run_steering(ckpt: Path, name: str, alphas: list[float], device: str = 'auto') -> dict:
    dev = resolve_device(device)
    configure_runtime(dev)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(c3.DATA / 'tokenizer.json'))
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    meta = ck['meta']
    from . import track4_scale_growth as t4c
    if meta['arm'] in t4c.ARMS:
        net, _ = t4c.build_scale_arm(meta['arm'], int(meta['seed']), vocab=c3.VOCAB, length=c3.MAX_SEQ)
    else:
        net, _ = t2a.build_arm(meta['arm'], int(meta['seed']), vocab=c3.VOCAB, length=c3.MAX_SEQ, layers=int(meta.get('layers', 6)))
    net.load_state_dict(ck['weights'])
    net.to(dev)
    net.eval()

    train_recs = c3.load_stage_records('train', (1, 2, 3, 4))
    val_recs = c3.load_stage_records('val', (1, 2, 3, 4))
    bel_val = [(r, ids) for r, ids in val_recs if r['source'] == 'belief' and r['prompt']]
    protos_excess, protos_raw, v_rand = extract_prototypes(net, train_recs, per_class=32)

    strict = bool(meta.get('strict', False))
    rows_excess = _sweep(net, tok, bel_val, protos_excess, v_rand, alphas, strict, 'excess', name)
    rows_raw = _sweep(net, tok, bel_val, protos_raw, v_rand, alphas, strict, 'raw', name)

    out_obj = dict(
        name=name,
        ckpt=str(ckpt),
        meta=meta,
        strict=strict,
        norm='rms',
        rows=rows_excess,
        rows_excess=rows_excess,
        rows_raw=rows_raw,
    )
    write_json(OUT / f'{name}.json', out_obj)
    return out_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--name', type=str, required=True)
    parser.add_argument('--alphas', type=str, default='0.0,0.25,0.5,1.0,2.0,4.0')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    alphas = [float(x) for x in args.alphas.split(',') if x.strip()]
    run_steering(Path(args.ckpt), args.name, alphas, device=args.device)


if __name__ == '__main__':
    main()
