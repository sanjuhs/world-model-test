"""Backfill exact full-val seen_tok_ppl, centered rank, and dual-rail diff rank onto saved Track 2 JSONs."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from curriculum import corpus_v3 as c3
from . import phase0_health as health
from . import track2_architectures as t2a
from . import track2_train as t2t
from .progression import RUNS, write_json

OUT = RUNS / 'track2'


@torch.inference_mode()
def audit_checkpoint(net, val_recs, seen_mask: torch.Tensor) -> dict:
    net.eval()
    seen_ce = unseen_ce = 0.0
    seen_toks = unseen_toks = 0
    state_gram = state_sum = diff_gram = None
    state_n = 0
    d_rail = getattr(net, 'd_rail', None)

    for start in range(0, len(val_recs), 64):
        chunk = val_recs[start:start + 64]
        bx, by = t2t.collate_records(chunk)
        states, _ = t2t.encode_with_means(net, bx)
        valid = by != -100
        logits = net.logits(states[-1])
        pt = F.cross_entropy(logits.reshape(-1, c3.VOCAB), by.reshape(-1),
                             ignore_index=-100, reduction='none').reshape_as(by)
        bv, pv = by[valid], pt[valid]
        m = seen_mask[bv]
        seen_ce += float(pv[m].sum())
        seen_toks += int(m.sum())
        unseen_ce += float(pv[~m].sum())
        unseen_toks += int((~m).sum())

        st = states[-1][valid].double()
        g = st.T @ st
        state_gram = g if state_gram is None else state_gram + g
        ss = st.sum(0)
        state_sum = ss if state_sum is None else state_sum + ss
        state_n += int(st.size(0))
        if d_rail is not None:
            dv = st[:, :d_rail] - st[:, d_rail:]
            dg = dv.T @ dv
            diff_gram = dg if diff_gram is None else diff_gram + dg

    mean_st = state_sum / max(1, state_n)
    cov = state_gram - torch.outer(mean_st, mean_st) * state_n
    cen_geom = health.geometry(cov)
    diff_geom = health.geometry(diff_gram) if diff_gram is not None else None
    return dict(
        seen_tok_ppl=round(math.exp(seen_ce / max(1, seen_toks)), 3) if seen_toks > 0 else None,
        seen_tok_nll=round(seen_ce / max(1, seen_toks), 4) if seen_toks > 0 else None,
        unseen_tok_count=unseen_toks,
        unseen_tok_nll=round(unseen_ce / max(1, unseen_toks), 4) if unseen_toks > 0 else None,
        l6_centered_rank=round(cen_geom['rank'], 3),
        l6_centered_top1=round(cen_geom['top_energy'], 4),
        l6_diff_rank=round(diff_geom['rank'], 3) if diff_geom is not None else None,
        l6_diff_top1=round(diff_geom['top_energy'], 4) if diff_geom is not None else None,
    )


def main() -> None:
    torch.set_num_threads(1)
    train_recs = c3.load_stage_records('train', (1, 2, 3, 4))
    val_recs = c3.load_stage_records('val', (1, 2, 3, 4))
    seen_mask = torch.zeros(c3.VOCAB, dtype=torch.bool)
    for _, ids in train_recs:
        for tid in ids:
            if 0 <= tid < c3.VOCAB:
                seen_mask[int(tid)] = True

    for json_path in sorted(OUT.glob('*_s101.json')):
        if json_path.name == 'results.json':
            continue
        pt_path = json_path.with_suffix('.pt')
        if not pt_path.exists():
            print(f'[skip no .pt] {json_path.name}', flush=True)
            continue
        data = json.loads(json_path.read_text())
        arm = data['meta']['arm']
        ck = torch.load(pt_path, map_location='cpu', weights_only=False)
        net, _ = t2a.build_arm(arm, int(data['meta']['seed']), vocab=c3.VOCAB, length=c3.MAX_SEQ, layers=6)
        net.load_state_dict(ck['weights'])
        extra = audit_checkpoint(net, val_recs, seen_mask)
        data['eval'].update(extra)
        write_json(json_path, data)
        print(f"[AUDIT {arm:26s}] seen_ppl={extra['seen_tok_ppl']} unseen_nll={extra['unseen_tok_nll']} "
              f"cen_r={extra['l6_centered_rank']:.2f} diff_r={extra['l6_diff_rank']}", flush=True)


if __name__ == '__main__':
    main()
