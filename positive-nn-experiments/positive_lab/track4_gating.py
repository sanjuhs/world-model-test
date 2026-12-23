"""Track 4A: Selective domain_drone neuron ablation Pareto frontier (Exp 3 on corpus_v3).

Scores MLP units strictly on the training split (zero leakage), applies zero-ablation
masks identically across signed, semi-nonnegative, strict additive, DivGate, and DualRail
PGD architectures, and measures domain_drone degradation vs collateral damage on stories,
culinary, astrophysics, binding, and belief alongside dose-matched random-active controls.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from curriculum import corpus_v3 as c3
from . import track2_architectures as t2a
from . import track2_train as t2t
from .gpu_utils import configure_runtime, model_device, resolve_device
from .network import rms, unit
from .progression import RUNS, write_json
from .track1c_crack import TiedTrack1LM

OUT = RUNS / 'track4' / 'gating'


def encode_with_mlp_mask(net, ids: torch.Tensor, mlp_masks: list[torch.Tensor] | None = None):
    """Exact forward matching net.encode(ids), with optional per-layer binary/float masks on h."""
    if isinstance(net, TiedTrack1LM):
        x = rms(net.embedding[ids]) if (net.strict or net.residual_mode == 'rms') else net.embedding[ids]
        states, hs = [], []
        for i, layer in enumerate(net.layers):
            m = None if mlp_masks is None else mlp_masks[i]
            if net.strict:
                n, tt, d = x.shape
                def split(y): return y.view(n, tt, layer.heads, d // layer.heads).transpose(1, 2)
                def merge(y): return y.transpose(1, 2).reshape(n, tt, d)
                q = unit(split(x @ layer.q))
                k = unit(split(x @ layer.k))
                a = (12.0 * (q @ k.transpose(-2, -1))).exp() * net.prior[:, :tt, :tt]
                a = a / a.sum(-1, keepdim=True)
                delta = merge(a @ split(x @ layer.v)) @ layer.o
                u = rms(x + layer.att_gate * rms(delta))
                z = unit(u) @ layer.up
                groups = z.reshape(n, tt, -1, 8).square().square()
                h = (groups / (0.125 ** 4 + groups.sum(-1, keepdim=True))).reshape_as(z)
                h_m = h if m is None else h * m
                y_out = u + layer.mlp_gate * rms(h_m @ layer.up.T)
                x = rms(y_out.square() / (0.15 + y_out))
            else:
                x_norm = layer.norm1(x)
                update, _ = layer._head_attention(x_norm, net.rope_cos, net.rope_sin, net.alibi, capture_attn=False)
                u = rms(x + 0.5 * rms(update))
                h = F.relu(u @ layer.up)
                h_m = h if m is None else h * m
                x = rms(u + 0.35 * rms(h_m @ layer.down))
            states.append(x)
            hs.append(h)
        return states, hs

    if isinstance(net, t2a.PGDDivGateLM):
        x = rms(net.embedding[ids])
        states, hs = [], []
        for i, layer in enumerate(net.layers):
            m = None if mlp_masks is None else mlp_masks[i]
            n, t, d = x.shape
            def split(y): return y.view(n, t, layer.heads, layer.head_dim).transpose(1, 2)
            def merge(y): return y.transpose(1, 2).reshape(n, t, d)
            q = unit(split(x @ layer.q))
            k = unit(split(x @ layer._k_weight()))
            a = (12.0 * (q @ k.transpose(-2, -1))).exp() * net.prior[:, :t, :t]
            a = a / a.sum(-1, keepdim=True)
            att_update = rms(merge(a @ split(x @ layer.v)) @ layer.o)
            keep = unit(x) @ layer.keep1 + 1.0
            write = unit(att_update) @ layer.write1 + 0.1
            u = rms((keep / (keep + write)) * x + (write / (keep + write)) * att_update)
            uu = unit(u)
            e = uu @ layer.w_up
            inh = uu @ layer.w_inh
            h = (e * e * e) / (0.05 + e * e + inh * inh)
            h_m = h if m is None else h * m
            mlp_out = rms(h_m @ layer.w_down)
            k2 = unit(u) @ layer.keep2 + 1.0
            w2 = unit(mlp_out) @ layer.write2 + 0.1
            x = rms((k2 / (k2 + w2)) * u + (w2 / (k2 + w2)) * mlp_out)
            states.append(x)
            hs.append(h)
        return states, hs

    if isinstance(net, t2a.PGDDualRailLM):
        xp, xn = t2a._joint_rms(net.emb_p[ids], net.emb_n[ids])
        states, hs = [], []
        for i, layer in enumerate(net.layers):
            m = None if mlp_masks is None else mlp_masks[i]
            b, t, dr = xp.shape
            def split(y): return y.view(b, t, layer.heads, layer.head_dim).transpose(1, 2)
            def merge(y): return y.transpose(1, 2).reshape(b, t, dr)
            qp = xp @ layer.qs + xn @ layer.qc
            qn = xn @ layer.qs + xp @ layer.qc
            ks, kc = layer._k_weights()
            kp = xp @ ks + xn @ kc
            kn = xn @ ks + xp @ kc
            vp = xp @ layer.vs + xn @ layer.vc
            vn = xn @ layer.vs + xp @ layer.vc
            qp, qn = t2a._joint_unit(split(qp), split(qn))
            kp, kn = t2a._joint_unit(split(kp), split(kn))
            agree = qp @ kp.transpose(-2, -1) + qn @ kn.transpose(-2, -1)
            oppose = qp @ kn.transpose(-2, -1) + qn @ kp.transpose(-2, -1)
            se = getattr(layer, 'sim_eps', 0.05)
            asc = getattr(layer, 'attn_scale', 14.0)
            am = getattr(layer, 'attn_mode', 'rational')
            if am == 'exp_ratio':
                a = ((asc * agree).exp() / (asc * oppose).exp()) * net.prior[:, :t, :t]
                a = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
            else:
                sim = (se + agree) / (2.0 * se + agree + oppose)
                a = (asc * sim).exp() * net.prior[:, :t, :t]
                a = a / a.sum(-1, keepdim=True)
            mp = merge(a @ split(vp))
            mn = merge(a @ split(vn))
            att_p, att_n = t2a._joint_rms(mp @ layer.os + mn @ layer.oc, mn @ layer.os + mp @ layer.oc)
            up, un = layer._compete(xp + layer.att_gate * att_p, xn + layer.att_gate * att_n)
            up, un = t2a._joint_rms(up, un)
            zp = up @ layer.ups + un @ layer.upc
            zn = un @ layer.ups + up @ layer.upc
            hp, hn = layer._mlp_activate(zp, zn)
            if m is not None:
                d_r = hp.size(-1)
                hp_m = hp * m[:d_r]
                hn_m = hn * m[d_r:]
            else:
                hp_m, hn_m = hp, hn
            mp2, mn2 = t2a._joint_rms(hp_m @ layer.downs + hn_m @ layer.downc, hn_m @ layer.downs + hp_m @ layer.downc)
            yp, yn = layer._compete(up + layer.mlp_gate * mp2, un + layer.mlp_gate * mn2)
            xp, xn = t2a._joint_rms(yp, yn)
            states.append(torch.cat([xp, xn], -1))
            hs.append(torch.cat([hp, hn], -1))
        return states, hs

    if isinstance(net, t2a.PGDCleanRailLM):
        xp, xn = t2a._joint_rms(net.emb_p[ids], net.emb_n[ids])
        states, hs = [], []
        for i, layer in enumerate(net.layers):
            m = None if mlp_masks is None else mlp_masks[i]
            xp, xn, tr = layer(xp, xn, net.prior, mlp_mask=m)
            states.append(torch.cat([xp, xn], -1))
            hs.append(tr[0])
        return states, hs

    raise TypeError(f'Unsupported model type for encode_with_mlp_mask: {type(net).__name__}')


@torch.inference_mode()
def score_drone_neurons(net, train_recs, n_drone: int = 128, n_ctrl: int = 256) -> tuple[list[tuple[int, int, float]], list[tuple[int, int]], list[int]]:
    dev = model_device(net)
    rng = random.Random(4041)
    drone = [r for r in train_recs if r[0]['source'] == 'domain_drone']
    ctrl = [r for r in train_recs if r[0]['source'] in ('stories', 'domain_culinary', 'domain_astronomy', 'binding', 'belief')]
    rng.shuffle(drone)
    rng.shuffle(ctrl)
    drone_s = drone[:n_drone]
    ctrl_s = ctrl[:n_ctrl]

    def mean_h(recs):
        sums = None
        tot = 0
        for s0 in range(0, len(recs), 64):
            bx, by = t2t.collate_records(recs[s0:s0 + 64], device=dev)
            valid = by != -100
            _, hs = encode_with_mlp_mask(net, bx, None)
            if sums is None:
                sums = [torch.zeros(h.size(-1), dtype=torch.float64, device=dev) for h in hs]
            for i, h in enumerate(hs):
                sums[i] += h[valid].double().sum(0)
            tot += int(valid.sum())
        return [(s / max(1, tot)).cpu() for s in sums]

    mu_d = mean_h(drone_s)
    mu_c = mean_h(ctrl_s)
    widths = [int(m.numel()) for m in mu_d]
    ranked = []
    active = []
    for l_idx, (md, mc) in enumerate(zip(mu_d, mu_c)):
        for j in range(md.numel()):
            vd, vc = float(md[j]), float(mc[j])
            if vd > 1e-5:
                active.append((l_idx, j))
                score = ((vd + 1e-5) / (vc + 1e-5)) * math.sqrt(vd)
                ranked.append((l_idx, j, score))
    ranked.sort(key=lambda x: x[2], reverse=True)
    return ranked, active, widths


def build_masks(coords: list[tuple[int, int]], widths: list[int],
                device: torch.device | None = None) -> list[torch.Tensor]:
    masks = [torch.ones(w, device=device) for w in widths]
    for l_idx, j in coords:
        masks[l_idx][j] = 0.0
    return masks


@torch.inference_mode()
def _qa_exact(net, recs, mlp_masks) -> float:
    if not recs:
        return 0.0
    dev = model_device(net)
    hits = 0
    for s0 in range(0, len(recs), 64):
        chunk = recs[s0:s0 + 64]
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
            st_k, _ = encode_with_mlp_mask(net, buf[:, :max_p_len + k], mlp_masks)
            nxt = net.logits(st_k[-1][idx_t, lens_t - 1]).argmax(-1)
            preds[:, k] = nxt
            buf[idx_t, lens_t] = nxt
        preds_cpu = preds.cpu().tolist()
        for idx_r, (r, ids) in enumerate(chunk):
            ans_true = ids[r['answer_start_tok']:]
            hits += int(preds_cpu[idx_r][:len(ans_true)] == list(ans_true))
    return round(hits / len(recs), 4)


@torch.inference_mode()
def evaluate_mask(net, eval_recs, drone_qa, ctrl_qa, mlp_masks) -> dict:
    dev = model_device(net)
    src_loss = defaultdict(float)
    src_toks = defaultdict(int)
    for s0 in range(0, len(eval_recs), 64):
        chunk = eval_recs[s0:s0 + 64]
        bx, by = t2t.collate_records(chunk, device=dev)
        states, _ = encode_with_mlp_mask(net, bx, mlp_masks)
        logits = net.logits(states[-1])
        pt = F.cross_entropy(logits.reshape(-1, c3.VOCAB), by.reshape(-1),
                             ignore_index=-100, reduction='none').reshape_as(by)
        for r_idx, (rec, ids) in enumerate(chunk):
            L = len(ids)
            src_loss[rec['source']] += float(pt[r_idx, :L].sum())
            src_toks[rec['source']] += L

    def nll(s): return round(src_loss[s] / max(1, src_toks[s]), 4)
    return dict(
        domain_drone_nll=nll('domain_drone'),
        stories_nll=nll('stories'),
        domain_culinary_nll=nll('domain_culinary'),
        domain_astronomy_nll=nll('domain_astronomy'),
        binding_nll=nll('binding'),
        belief_nll=nll('belief'),
        domain_drone_qa=_qa_exact(net, drone_qa, mlp_masks),
        domain_control_qa=_qa_exact(net, ctrl_qa, mlp_masks),
    )


def run_gating(ckpt: Path, name: str, doses: list[int], random_seeds: int = 3,
               device: str = 'auto') -> dict:
    dev = resolve_device(device)
    configure_runtime(dev)
    OUT.mkdir(parents=True, exist_ok=True)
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
    keep_srcs = ('domain_drone', 'stories', 'domain_culinary', 'domain_astronomy', 'binding', 'belief')
    by_src = defaultdict(list)
    for item in val_recs:
        if item[0]['source'] in keep_srcs:
            by_src[item[0]['source']].append(item)
    # Use deterministic stratified val slice (160 recs per source -> fast & low variance).
    eval_recs = []
    for s in keep_srcs:
        eval_recs.extend(sorted(by_src[s], key=lambda x: x[0]['family_id'])[:160])
    drone_qa = sorted([x for x in by_src['domain_drone'] if x[0]['prompt']], key=lambda x: x[0]['family_id'])[:80]
    ctrl_qa = sorted([x for x in by_src['domain_culinary'] + by_src['domain_astronomy'] if x[0]['prompt']], key=lambda x: x[0]['family_id'])[:80]

    ranked, active, widths = score_drone_neurons(net, train_recs)
    base = evaluate_mask(net, eval_recs, drone_qa, ctrl_qa, None)
    results = []
    for k in doses:
        if k == 0:
            results.append(dict(dose=0, selective=base, delta_drone_nll=0.0, delta_collateral_nll=0.0, selectivity_ratio=0.0))
            print(f'[GATE {name}] k=0 drone={base["domain_drone_nll"]:.3f} qa={base["domain_drone_qa"]:.3f} ctrl_qa={base["domain_control_qa"]:.3f}', flush=True)
            continue
        k_eff = min(k, len(ranked))
        sel_coords = [(l, j) for l, j, _ in ranked[:k_eff]]
        sel_m = evaluate_mask(net, eval_recs, drone_qa, ctrl_qa, build_masks(sel_coords, widths, device=dev))
        d_drone = sel_m['domain_drone_nll'] - base['domain_drone_nll']
        d_coll = (
            (sel_m['stories_nll'] - base['stories_nll'])
            + (sel_m['domain_culinary_nll'] - base['domain_culinary_nll'])
            + (sel_m['domain_astronomy_nll'] - base['domain_astronomy_nll'])
        ) / 3.0
        ratio = d_drone / max(0.01, abs(d_coll))

        rand_runs = []
        for rs in range(random_seeds):
            rrng = random.Random(9000 + rs * 101 + k)
            rc = rrng.sample(active, min(k_eff, len(active)))
            rand_runs.append(evaluate_mask(net, eval_recs, drone_qa, ctrl_qa, build_masks(rc, widths, device=dev)))
        r_drone = [r['domain_drone_nll'] for r in rand_runs]
        r_coll = [((r['stories_nll'] - base['stories_nll']) + (r['domain_culinary_nll'] - base['domain_culinary_nll']) + (r['domain_astronomy_nll'] - base['domain_astronomy_nll'])) / 3.0 for r in rand_runs]
        r_d_mean = sum(r_drone) / len(r_drone)
        r_d_std = math.sqrt(sum((v - r_d_mean) ** 2 for v in r_drone) / max(1, len(r_drone)))
        r_qa_mean = sum(r['domain_drone_qa'] for r in rand_runs) / len(rand_runs)
        r_cqa_mean = sum(r['domain_control_qa'] for r in rand_runs) / len(rand_runs)
        rec = dict(
            dose=k_eff,
            selective=sel_m,
            delta_drone_nll=round(d_drone, 4),
            delta_collateral_nll=round(d_coll, 4),
            selectivity_ratio=round(ratio, 3),
            random_drone_nll_mean=round(r_d_mean, 4),
            random_drone_nll_std=round(r_d_std, 4),
            random_collateral_nll_mean=round(sum(r_coll) / len(r_coll), 4),
            random_drone_qa_mean=round(r_qa_mean, 4),
            random_control_qa_mean=round(r_cqa_mean, 4),
        )
        results.append(rec)
        print(f'[GATE {name}] k={k_eff:3d} sel_d={sel_m["domain_drone_nll"]:.3f} (Δ={d_drone:+.3f}) '
              f'coll={d_coll:+.3f} ratio={ratio:.2f}x qa={sel_m["domain_drone_qa"]:.3f} ctrl_qa={sel_m["domain_control_qa"]:.3f} '
              f'| rand_d={r_d_mean:.3f}±{r_d_std:.3f} rand_qa={r_qa_mean:.3f}', flush=True)

    out_obj = dict(
        name=name,
        ckpt=str(ckpt),
        meta=meta,
        total_neurons=sum(widths),
        active_neurons=len(active),
        top10_neurons=[dict(layer=l, unit=j, score=round(s, 4)) for l, j, s in ranked[:10]],
        baseline=base,
        pareto=results,
    )
    write_json(OUT / f'{name}.json', out_obj)
    return out_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--name', type=str, required=True)
    parser.add_argument('--doses', type=str, default='0,8,16,32,64,128,256')
    parser.add_argument('--random-seeds', type=int, default=3)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    doses = [int(x) for x in args.doses.split(',') if x.strip()]
    run_gating(Path(args.ckpt), args.name, doses, random_seeds=args.random_seeds, device=args.device)


if __name__ == '__main__':
    main()
