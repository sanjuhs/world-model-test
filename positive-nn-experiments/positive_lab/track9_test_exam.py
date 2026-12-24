"""Track 9: Zero-leakage sealed `test`-split grand exam across champion checkpoints.

Evaluates the `corpus_v3` `test` split strictly once at the end of the campaign.
All calibration batches, seen-token masks, gating neuron scores, and steering
class prototypes are fit EXCLUSIVELY on the `train` split.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import torch
from tokenizers import Tokenizer

from curriculum import corpus_v3 as c3
from . import track2_architectures as t2a
from . import track2_train as t2t
from . import track3_curriculum as t3
from . import track4_gating as t4g
from . import track4_scale_growth as t4c
from . import track4_steering as t4s
from .gpu_utils import configure_runtime, resolve_device
from .progression import RUNS, write_json

OUT = RUNS / 'track9' / 'sealed_test'
T10_OUT = RUNS / 'track10' / 'sealed_test'
DEFAULT_SCALE_DIR = RUNS / 'track4' / 'scale'

CHAMPIONS: list[tuple[str, str]] = [
    ('t8_signed_w256_8L_grow_ls_s101.pt', 'signed_w256_8L_s101'),
    ('t8_signed_w256_12L_grow_ls_s101.pt', 'signed_w256_12L_s101'),
    ('t8_signed_w256_12L_grow_ls_s202.pt', 'signed_w256_12L_s202'),
    ('t7_semi_w256_8L_grow_ls_s101.pt', 'semi_w256_8L_s101'),
    ('t7_semi_w256_8L_grow_ls_boost5500_s101.pt', 'semi_w256_8L_boost5500'),
    ('t7_semi_w256_12L_grow_ls_s101.pt', 'semi_w256_12L_s101'),
    ('t7_semi_w256_12L_grow_ls_s202.pt', 'semi_w256_12L_s202'),
    ('t7_semi_w256_12L_grow_ls_boost7000_s101.pt', 'semi_w256_12L_boost7000'),
    ('t8_dualrail_exp_w128_8L_divwta_grow_ls_boost9500_s101.pt', 't8_exp_w128_8L_boost9500'),
    ('t9_cleanrail_unipolar_w128_8L_grow_ls_boost8000_s101.pt', 't9_cleanrail_uni_w128_8L_boost8000'),
    ('t9_cleanrail_unipolar_w128_8L_grow_ls_s202.pt', 't9_cleanrail_uni_w128_8L_s202'),
    ('t9_cleanrail_unipolar_w192_8L_grow_ls_s101.pt', 't9_cleanrail_uni_w192_8L_s101'),
    ('t9_cleanrail_unipolar_w192_8L_grow_ls_boost7000_s101.pt', 't9_cleanrail_uni_w192_8L_boost7000'),
    ('t9_cleanrail_bipolar_w128_8L_grow_ls_boost11000_s101.pt', 't9_cleanrail_bi_w128_8L_boost11000'),
]

T10_CHAMPIONS: list[tuple[str, str]] = [
    ('t10_cleanrail_hybrid_w128_8L_grow_ls_s101.pt', 't10_cleanrail_hybrid_w128_8L_s101'),
    ('t10_cleanrail_hybrid_w192_8L_grow_ls_boost8000_s101.pt', 't10_cleanrail_hybrid_w192_8L_boost8000'),
    ('t10_cleanrail_hybrid_w192_8L_grow_ls_boost12000_s101.pt', 't10_cleanrail_hybrid_w192_8L_boost12000'),
    ('t10_cleanrail_hybrid_w128_12L_grow_ls_boost10500_s101.pt', 't10_cleanrail_hybrid_w128_12L_boost10500'),
    ('t10_cleanrail_hybrid_w128_12L_grow_ls_boost15000_s101.pt', 't10_cleanrail_hybrid_w128_12L_boost15000'),
    ('t10_cleanrail_sbipolar_w192_8L_grow_ls_boost10000_s101.pt', 't10_cleanrail_sbipolar_w192_8L_boost10000'),
    ('t10_cleanrail_sbipolar_w128_12L_grow_ls_boost10500_s101.pt', 't10_cleanrail_sbipolar_w128_12L_boost10500'),
    ('t10_cleanrail_sbipolar_w192_12L_grow_ls_s101.pt', 't10_cleanrail_sbipolar_w192_12L_s101'),
    ('t10_cleanrail_sbipolar_w192_12L_grow_ls_boost10500_s101.pt', 't10_cleanrail_sbipolar_w192_12L_boost10500'),
    ('t10_cleanrail_sbipolar_w192_12L_grow_ls_boost15000_s101.pt', 't10_cleanrail_sbipolar_w192_12L_boost15000'),
]


def _load_model(ckpt_path: Path, dev: torch.device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    meta = ck['meta']
    arm = meta['arm']
    seed = int(meta['seed'])
    if arm in t4c.ARMS:
        net, built_meta = t4c.build_scale_arm(arm, seed, vocab=c3.VOCAB, length=c3.MAX_SEQ)
    else:
        net, built_meta = t2a.build_arm(arm, seed, vocab=c3.VOCAB, length=c3.MAX_SEQ,
                                        layers=int(meta.get('layers', 6)))
    merged_meta = {**built_meta, **meta}
    net.load_state_dict(ck['weights'])
    t2a.assert_effective_nonneg(net)
    net.to(dev)
    net.eval()
    return net, merged_meta


def _run_sealed_gating(net, train_recs, eval_recs, drone_qa, ctrl_qa, doses: list[int],
                       random_seeds: int, dev: torch.device, name: str) -> dict:
    ranked, active, widths = t4g.score_drone_neurons(net, train_recs)
    base = t4g.evaluate_mask(net, eval_recs, drone_qa, ctrl_qa, None)
    results = []
    for k in doses:
        if k == 0:
            results.append(dict(
                dose=0, selective=base, delta_drone_nll=0.0,
                delta_collateral_nll=0.0, selectivity_ratio=0.0,
            ))
            continue
        k_eff = min(k, len(ranked))
        sel_coords = [(l, j) for l, j, _ in ranked[:k_eff]]
        sel_m = t4g.evaluate_mask(net, eval_recs, drone_qa, ctrl_qa,
                                  t4g.build_masks(sel_coords, widths, device=dev))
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
            rand_runs.append(t4g.evaluate_mask(net, eval_recs, drone_qa, ctrl_qa,
                                               t4g.build_masks(rc, widths, device=dev)))
        r_drone = [r['domain_drone_nll'] for r in rand_runs]
        r_coll = [
            ((r['stories_nll'] - base['stories_nll'])
             + (r['domain_culinary_nll'] - base['domain_culinary_nll'])
             + (r['domain_astronomy_nll'] - base['domain_astronomy_nll'])) / 3.0
            for r in rand_runs
        ]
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
        print(f'  [TEST GATE {name}] k={k_eff:4d} Δd={d_drone:+.3f} coll={d_coll:+.3f} '
              f'ratio={ratio:.2f}x qa={sel_m["domain_drone_qa"]:.3f} cqa={sel_m["domain_control_qa"]:.3f}',
              flush=True)

    return dict(
        total_neurons=sum(widths),
        active_neurons=len(active),
        top10_neurons=[dict(layer=l, unit=j, score=round(s, 4)) for l, j, s in ranked[:10]],
        baseline=base,
        pareto=results,
    )


def _summarize_one(res: dict) -> dict:
    ev = res['eval']
    pr = ev['probes']
    cand = [r for r in res['gating']['pareto'] if r['dose'] > 0]
    bg = max(cand, key=lambda r: r['selectivity_ratio'])
    be = max([r for r in res['steering']['rows_excess'] if r['alpha'] > 0], key=lambda r: r['mean_flip_rate'])
    br = max([r for r in res['steering']['rows_raw'] if r['alpha'] > 0], key=lambda r: r['mean_flip_rate'])
    return dict(
        name=res['name'],
        arm=res['meta']['arm'],
        seed=res['meta']['seed'],
        parameters=res['meta'].get('parameters'),
        strict=bool(res['meta'].get('strict', False)),
        semi=bool(res['meta'].get('semi', False)),
        overall_ppl=ev['overall_ppl'],
        seen_tok_ppl=ev['seen_tok_ppl'],
        prose_ppl=ev['prose_ppl'],
        l6_rank=ev['l6_rank'],
        l6_centered_rank=ev['l6_centered_rank'],
        attention_delta_ce=ev['attention_delta_ce'],
        domain_drone_nll=ev['domain_drone_nll'],
        eff_units_last=ev['eff_units_last'],
        dead_layers=ev['dead_layers'],
        binding_whole=pr['binding']['whole_families'],
        binding_s12_whole=pr['binding_s12']['whole_families'],
        binding_s12_exact=pr['binding_s12']['exact_rate'],
        binding_s34_whole=pr['binding_s34']['whole_families'],
        binding_s34_exact=pr['binding_s34']['exact_rate'],
        belief_whole=pr['belief']['whole_families'],
        belief_exact=pr['belief']['exact_rate'],
        belief_nll=res['gating']['baseline']['belief_nll'],
        math_exact=pr['math_skills']['exact'],
        math_rate=pr['math_skills']['exact_rate'],
        drone_qa=pr['domain_drone_qa']['exact_rate'],
        ctrl_qa=pr['domain_control_qa']['exact_rate'],
        gate_best_dose=bg['dose'],
        gate_best_ratio=bg['selectivity_ratio'],
        gate_best_delta_drone=bg['delta_drone_nll'],
        gate_best_delta_coll=bg['delta_collateral_nll'],
        gate_best_drone_qa=bg['selective']['domain_drone_qa'],
        gate_best_ctrl_qa=bg['selective']['domain_control_qa'],
        steer_excess_alpha=be['alpha'],
        steer_excess_flip=be['mean_flip_rate'],
        steer_excess_valid=be['mean_valid_label_rate'],
        steer_raw_alpha=br['alpha'],
        steer_raw_flip=br['mean_flip_rate'],
        steer_raw_valid=br['mean_valid_label_rate'],
        exits={k: v['overall_ppl'] for k, v in res['early_exits'].items()},
        elapsed_seconds=res['elapsed_seconds'],
    )


def run_sealed_exam(ckpt_specs: list[tuple[Path, str]], doses: list[int],
                    alphas: list[float], random_seeds: int = 3,
                    out_dir: Path | None = None, device: str = 'auto') -> dict:
    dev = resolve_device(device)
    configure_runtime(dev)
    target_dir = OUT if out_dir is None else Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(c3.DATA / 'tokenizer.json'))
    train_recs = c3.load_stage_records('train', (1, 2, 3, 4))
    test_recs = c3.load_stage_records('test', (1, 2, 3, 4))

    seen_tok_ids = {tid for _, ids in train_recs for tid in ids}
    seen_mask = torch.zeros(c3.VOCAB, dtype=torch.bool)
    for tid in seen_tok_ids:
        if 0 <= tid < c3.VOCAB:
            seen_mask[int(tid)] = True

    pool = t3.CorpusV3FamilyPool(train_recs)
    flat_recs = list(pool.flat)
    rng = random.Random(9999)
    rng.shuffle(flat_recs)
    cal_batches = [t2t.collate_records(flat_recs[i:i + 48]) for i in range(0, min(len(flat_recs), 48 * 8), 48)]

    keep_srcs = ('domain_drone', 'stories', 'domain_culinary', 'domain_astronomy', 'binding', 'belief')
    by_src = defaultdict(list)
    for item in test_recs:
        if item[0]['source'] in keep_srcs:
            by_src[item[0]['source']].append(item)
    eval_recs = []
    for s in keep_srcs:
        eval_recs.extend(sorted(by_src[s], key=lambda x: x[0]['family_id'])[:160])
    drone_qa = sorted([x for x in by_src['domain_drone'] if x[0]['prompt']], key=lambda x: x[0]['family_id'])[:80]
    ctrl_qa = sorted([x for x in by_src['domain_culinary'] + by_src['domain_astronomy'] if x[0]['prompt']],
                     key=lambda x: x[0]['family_id'])[:80]
    bel_test = [(r, ids) for r, ids in test_recs if r['source'] == 'belief' and r['prompt']]

    print(f'[SEALED TEST EXAM] train={len(train_recs)} test={len(test_recs)} '
          f'gate_slice={len(eval_recs)} bel_test={len(bel_test)} device={dev}', flush=True)

    summaries = []
    for ckpt_path, name in ckpt_specs:
        if not ckpt_path.exists():
            print(f'[MISSING] {name}: {ckpt_path}', flush=True)
            continue
        t0 = time.monotonic()
        print(f'\n=== SEALED TEST: {name} ({ckpt_path.name}) ===', flush=True)
        net, meta = _load_model(ckpt_path, dev)
        strict = bool(meta.get('strict', False))

        eval_res = t3.evaluate_track3(net, cal_batches, test_recs, tok, strict, seen_tok_ids=seen_tok_ids)
        early_exits = t4c.evaluate_early_exits(net, test_recs, seen_mask, strict)
        gating = _run_sealed_gating(net, train_recs, eval_recs, drone_qa, ctrl_qa,
                                    doses, random_seeds, dev, name)
        protos_excess, protos_raw, v_rand = t4s.extract_prototypes(net, train_recs, per_class=32)
        rows_excess = t4s._sweep(net, tok, bel_test, protos_excess, v_rand, alphas, strict, 'test_excess', name)
        rows_raw = t4s._sweep(net, tok, bel_test, protos_raw, v_rand, alphas, strict, 'test_raw', name)

        elapsed = round(time.monotonic() - t0, 2)
        res = dict(
            name=name,
            split='test',
            ckpt=str(ckpt_path),
            meta=meta,
            train_count=len(train_recs),
            test_count=len(test_recs),
            eval=eval_res,
            early_exits=early_exits,
            gating=gating,
            steering=dict(strict=strict, norm='rms', rows_excess=rows_excess, rows_raw=rows_raw),
            elapsed_seconds=elapsed,
            torch=str(torch.__version__),
        )
        write_json(target_dir / f'{name}.json', res)
        s = _summarize_one(res)
        summaries.append(s)
        print(f'[DONE TEST {name}] ppl={s["overall_ppl"]:.3f} seen={s["seen_tok_ppl"]:.3f} '
              f'bind={s["binding_s12_whole"]}/{s["binding_s34_whole"]} bel={s["belief_whole"]}/48 '
              f'math={s["math_exact"]}/80 gate={s["gate_best_ratio"]:.2f}x@k={s["gate_best_dose"]} '
              f'steer={s["steer_excess_flip"]*100:.1f}%/{s["steer_raw_flip"]*100:.1f}% t={elapsed:.1f}s',
              flush=True)
        del net
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    summary_obj = dict(
        split='test',
        zero_leakage=True,
        train_count=len(train_recs),
        test_count=len(test_recs),
        doses=doses,
        alphas=alphas,
        random_seeds=random_seeds,
        models=summaries,
    )
    write_json(target_dir / 'summary.json', summary_obj)
    return summary_obj


def main() -> None:
    parser = argparse.ArgumentParser(description='Zero-leakage sealed corpus_v3 test-split grand exam.')
    parser.add_argument('--suite', type=str, choices=('track9', 'track10'), default='track9')
    parser.add_argument('--scale-dir', type=str, default=str(DEFAULT_SCALE_DIR))
    parser.add_argument('--out-dir', type=str, default='')
    parser.add_argument('--doses', type=str, default='0,32,64,128,256,512,1024')
    parser.add_argument('--alphas', type=str, default='0.0,0.5,1.0,2.0,4.0')
    parser.add_argument('--random-seeds', type=int, default=3)
    parser.add_argument('--only', type=str, default='', help='Comma-separated champion names to run')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    scale_dir = Path(args.scale_dir)
    roster = T10_CHAMPIONS if args.suite == 'track10' else CHAMPIONS
    out_dir = Path(args.out_dir) if args.out_dir else (T10_OUT if args.suite == 'track10' else OUT)
    only = {x.strip() for x in args.only.split(',') if x.strip()}
    specs = [(scale_dir / fn, name) for fn, name in roster if not only or name in only]
    doses = [int(x) for x in args.doses.split(',') if x.strip()]
    alphas = [float(x) for x in args.alphas.split(',') if x.strip()]
    run_sealed_exam(specs, doses, alphas, random_seeds=args.random_seeds,
                    out_dir=out_dir, device=args.device)


if __name__ == '__main__':
    main()
