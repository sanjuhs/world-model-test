"""Test whether Track 2 zero-subtraction strict architectures break rank-1 collapse on Track 1C-v2 Padded Speakers."""
from __future__ import annotations

import argparse
import json
import random
import time

import torch

from curriculum import padded_speakers as ps
from . import track1_padded_speakers as t1c
from . import track1c_crack as tc2
from . import track2_architectures as t2a
from .progression import RUNS, write_json

OUT = RUNS / 'track2' / 'padded_check'
ARMS = (
    't2_nonneg_phase0_s3',
    't2_nonneg_divgate',
    't2_nonneg_divgate_pgd',
    't2_nonneg_dualrail',
    't2_nonneg_dualrail_cp',
    't2_nonneg_dualrail_pgd',
    't2_nonneg_dualrail_cp_pgd',
)
STEPS = 4000


def run_arm(arm: str, seed: int = 101, steps: int = STEPS) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    res_path = OUT / f'{arm}_s{seed}.json'
    pt_path = OUT / f'{arm}_s{seed}.pt'
    if res_path.exists() and json.loads(res_path.read_text()).get('steps') == steps:
        return json.loads(res_path.read_text())

    ds = ps.build_dataset(ps.SEED)
    net, meta = t2a.build_arm(arm, seed, vocab=len(ps.VOCAB), length=tc2.MAX_LEN, layers=6)
    smoothing = float(meta.get('smoothing', 0.0))
    meta['smoothing'] = smoothing
    opt = torch.optim.AdamW(net.parameters(), lr=tc2.PEAK_LR, betas=(0.9, 0.95), weight_decay=0.01)

    rng = random.Random(seed + 4242)
    groups = list(ds['train_groups'])
    prose = list(ds['prose_seqs'])
    rng.shuffle(groups)
    rng.shuffle(prose)
    g_cur = p_cur = 0
    history = []
    start = time.monotonic()
    lp_sum = lq_sum = 0.0
    n_log = prose_clips = qa_clips = 0

    for step in range(1, steps + 1):
        lr = tc2.lr_at(step, steps, tc2.PEAK_LR)
        opt.param_groups[0]['lr'] = lr
        if g_cur + tc2.GROUPS_PER_STEP > len(groups):
            rng.shuffle(groups)
            g_cur = 0
        if p_cur + tc2.PROSE_PER_STEP > len(prose):
            rng.shuffle(prose)
            p_cur = 0
        qa_items = [r for g in groups[g_cur:g_cur + tc2.GROUPS_PER_STEP] for r in g]
        prose_items = prose[p_cur:p_cur + tc2.PROSE_PER_STEP]
        g_cur += tc2.GROUPS_PER_STEP
        p_cur += tc2.PROSE_PER_STEP

        lp_v, lq_v, pc, qc = tc2.decoupled_step(net, opt, qa_items, prose_items, smoothing=smoothing, qa_weight=tc2.QA_WEIGHT)
        lp_sum += lp_v
        lq_sum += lq_v
        prose_clips += int(pc)
        qa_clips += int(qc)
        n_log += 1
        if step in (1, 500, 1000, 2000, 3000, steps):
            rec = dict(step=step, prose_ce=round(lp_sum / n_log, 4), qa_ce=round(lq_sum / n_log, 4),
                       seconds=round(time.monotonic() - start, 2))
            history.append(rec)
            print(f'[pad {arm} s{seed}] step={step} p_ce={rec["prose_ce"]:.4f} q_ce={rec["qa_ce"]:.4f} t={rec["seconds"]}s', flush=True)
            lp_sum = lq_sum = 0.0
            n_log = 0

    t2a.assert_effective_nonneg(net)
    scores = t1c.evaluate_slices(net, ds['eval_slices'], meta['strict'])
    elapsed = round(time.monotonic() - start, 2)
    out_obj = dict(
        meta=meta, steps=steps, elapsed_seconds=elapsed,
        prose_clip_rate=round(prose_clips / steps, 4),
        qa_clip_rate=round(qa_clips / steps, 4),
        history=history, scores=scores, torch=str(torch.__version__),
    )
    torch.save(dict(meta=meta, weights=net.state_dict()), pt_path)
    write_json(res_path, out_obj)
    print(f'[DONE pad {arm} s{seed}] fam={scores["familiar_padded"]["whole_groups"]}/400 '
          f'ood={scores["ood_padding"]["whole_groups"]}/400 '
          f'rank={scores["familiar_padded"].get("rank", 0):.2f} t={elapsed}s', flush=True)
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
