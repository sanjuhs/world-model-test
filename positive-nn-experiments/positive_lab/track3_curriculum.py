"""Track 3: Paired-family decoupled optimization & smooth competence-gated curriculum on corpus_v3.

Compares 4 training schedules on identical models, budgets, and corpus_v3 splits:
  1. shuffled_coupled   : Flat random 48-record batch, single CE loss (Track 2 control)
  2. shuffled_decoupled : Paired-family 48-record batch, uniform stage sampling, decoupled clipping
  3. hard_staged        : Paired-family 48-record batch, hard 25/50/75% stage switches (zero replay)
  4. smooth_curriculum  : Paired-family 48-record batch, competence-gated smooth ramp + anti-forgetting floor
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
from torch.nn import functional as F
from tokenizers import Tokenizer

from curriculum import corpus_v3 as c3
from . import v3_sampling as sampling
from . import track2_architectures as t2a
from . import track2_train as t2t
from .gpu_utils import configure_runtime, model_device, resolve_device, save_checkpoint
from .progression import RUNS, write_json

OUT = RUNS / 'track3' / 'balanced'
BATCH = 48
STEPS = 2400
WARMUP = 180
PEAK_LR = 0.004
QA_WEIGHT = 2.0

SCHEDULES = (
    'shuffled_coupled',
    'shuffled_decoupled',
    'hard_staged',
    'smooth_curriculum',
)

STAGE_TARGETS: dict[int, tuple[float, float, float, float]] = {
    1: (1.00, 0.00, 0.00, 0.00),
    2: (0.35, 0.65, 0.00, 0.00),
    3: (0.20, 0.25, 0.55, 0.00),
    4: (0.15, 0.15, 0.25, 0.45),
}


class CorpusV3FamilyPool:
    """Stage-indexed training pool preserving complete counterfactual families."""

    def __init__(self, train_recs: list[tuple[dict, list[int]]]):
        self.flat = list(train_recs)
        self.by_stage_src: dict[tuple[int, str], list[tuple[dict, list[int]]]] = defaultdict(list)
        fam_buckets: dict[tuple[int, str, str], list[tuple[dict, list[int]]]] = defaultdict(list)
        for rec, ids in train_recs:
            st = int(rec['stage'])
            src = rec['source']
            if src in ('binding', 'belief', 'cognitive_core'):
                fam_buckets[(st, src, rec['family_id'])].append((rec, ids))
            else:
                self.by_stage_src[(st, src)].append((rec, ids))

        expected = {'binding': 4, 'belief': 4, 'cognitive_core': 2}
        self.fams_by_stage_src: dict[tuple[int, str], list[list[tuple[dict, list[int]]]]] = defaultdict(list)
        for (st, src, _fid), items in sorted(fam_buckets.items()):
            if len(items) == expected[src]:
                self.fams_by_stage_src[(st, src)].append(items)

        self._item_cur: dict[tuple[int, str], int] = defaultdict(int)
        self._fam_cur: dict[tuple[int, str], int] = defaultdict(int)

    def _draw_items(self, stage: int, src: str, count: int, rng: random.Random) -> list[tuple[dict, list[int]]]:
        key = (stage, src)
        pool = self.by_stage_src[key]
        if not pool:
            raise ValueError(f'Empty item pool for stage={stage}, source={src}')
        out = []
        for _ in range(count):
            cur = self._item_cur[key]
            if cur == 0 or cur >= len(pool):
                rng.shuffle(pool)
                cur = 0
            out.append(pool[cur])
            self._item_cur[key] = cur + 1
        return out

    def _draw_fams(self, stage: int, src: str, count: int, rng: random.Random) -> list[tuple[dict, list[int]]]:
        key = (stage, src)
        pool = self.fams_by_stage_src[key]
        if not pool:
            raise ValueError(f'Empty family pool for stage={stage}, source={src}')
        out = []
        for _ in range(count):
            cur = self._fam_cur[key]
            if cur == 0 or cur >= len(pool):
                rng.shuffle(pool)
                cur = 0
            out.extend(pool[cur])
            self._fam_cur[key] = cur + 1
        return out

    def _pick_stage(self, stage_probs: tuple[float, ...] | list[float], rng: random.Random) -> int:
        return rng.choices((1, 2, 3, 4), weights=stage_probs, k=1)[0]

    def sample_paired_batch(self, stage_probs: tuple[float, ...] | list[float], step: int,
                            rng: random.Random, batch_mode: str = 'standard') -> list[tuple[dict, list[int]]]:
        """Return exactly 48 records with complete counterfactual families."""
        batch: list[tuple[dict, list[int]]] = []
        if batch_mode == 'standard':
            n_stories, n_drone = 10, 5
            n_cul = 3 if (step % 2 == 1) else 2
            n_ast = 5 - n_cul
            n_bind, n_belief, n_core, n_math = 3, 2, 2, 4
        elif batch_mode == 'reasoning_boost':
            n_stories, n_drone = 5, 4
            n_cul = 2 if (step % 2 == 1) else 1
            n_ast = 3 - n_cul
            n_bind, n_belief, n_core, n_math = 5, 2, 1, 6
        else:
            raise ValueError(f'Unknown batch_mode: {batch_mode}')
        for _ in range(n_stories):
            batch.extend(self._draw_items(self._pick_stage(stage_probs, rng), 'stories', 1, rng))
        for _ in range(n_drone):
            batch.extend(self._draw_items(self._pick_stage(stage_probs, rng), 'domain_drone', 1, rng))
        for _ in range(n_cul):
            batch.extend(self._draw_items(self._pick_stage(stage_probs, rng), 'domain_culinary', 1, rng))
        for _ in range(n_ast):
            batch.extend(self._draw_items(self._pick_stage(stage_probs, rng), 'domain_astronomy', 1, rng))
        for _ in range(n_bind):
            batch.extend(self._draw_fams(self._pick_stage(stage_probs, rng), 'binding', 1, rng))
        for _ in range(n_belief):
            batch.extend(self._draw_fams(self._pick_stage(stage_probs, rng), 'belief', 1, rng))
        for _ in range(n_core):
            batch.extend(self._draw_fams(self._pick_stage(stage_probs, rng), 'cognitive_core', 1, rng))
        for _ in range(n_math):
            batch.extend(self._draw_items(self._pick_stage(stage_probs, rng), 'math_skills', 1, rng))
        assert len(batch) == BATCH, f'Expected {BATCH} records, got {len(batch)}'
        return batch


class CurriculumController:
    """Training-only competence-gated smooth curriculum controller (never accesses validation)."""

    def __init__(self, schedule: str, total_steps: int, ema_alpha: float = 0.05):
        if schedule not in SCHEDULES:
            raise ValueError(f'Unknown schedule: {schedule}')
        self.schedule = schedule
        self.total_steps = max(1, total_steps)
        self.ema_alpha = ema_alpha
        self.ramp_steps = max(1, self.total_steps // 16)
        self.stage = 1
        self.unlock_step = 0
        self.prev_probs = STAGE_TARGETS[1]
        self.qa_ema: float | None = None
        self.unlock_events: list[dict] = []

    def update_ema(self, qa_loss: float) -> None:
        if self.qa_ema is None:
            self.qa_ema = float(qa_loss)
        else:
            self.qa_ema = (1.0 - self.ema_alpha) * self.qa_ema + self.ema_alpha * float(qa_loss)

    def stage_probs(self, step: int) -> tuple[float, float, float, float]:
        if self.schedule == 'shuffled_decoupled':
            return (0.25, 0.25, 0.25, 0.25)
        if self.schedule == 'hard_staged':
            frac = (step - 1) / self.total_steps
            if frac < 0.25:
                return (1.0, 0.0, 0.0, 0.0)
            if frac < 0.50:
                return (0.0, 1.0, 0.0, 0.0)
            if frac < 0.75:
                return (0.0, 0.0, 1.0, 0.0)
            return (0.0, 0.0, 0.0, 1.0)
        if self.schedule == 'shuffled_coupled':
            return (0.25, 0.25, 0.25, 0.25)

        # smooth_curriculum: competence-gated unlock with ceiling fallback.
        cur_probs = self._interpolated(step)
        min_gap = int(0.125 * self.total_steps)
        reason = None
        if self.stage == 1:
            if step >= int(0.22 * self.total_steps):
                reason = 'ceiling'
            elif step >= min_gap and self.qa_ema is not None and self.qa_ema < 0.85:
                reason = 'competence'
        elif self.stage == 2:
            if step >= int(0.42 * self.total_steps):
                reason = 'ceiling'
            elif step >= self.unlock_step + min_gap and self.qa_ema is not None and self.qa_ema < 0.70:
                reason = 'competence'
        elif self.stage == 3:
            if step >= int(0.62 * self.total_steps):
                reason = 'ceiling'
            elif step >= self.unlock_step + min_gap and self.qa_ema is not None and self.qa_ema < 0.60:
                reason = 'competence'

        if reason is not None:
            old_stage = self.stage
            self.prev_probs = cur_probs
            self.stage += 1
            self.unlock_step = step
            self.unlock_events.append(dict(
                step=step,
                from_stage=old_stage,
                to_stage=self.stage,
                qa_ema=round(self.qa_ema, 4) if self.qa_ema is not None else None,
                reason=reason,
            ))
            return self._interpolated(step)
        return cur_probs

    def _interpolated(self, step: int) -> tuple[float, float, float, float]:
        target = STAGE_TARGETS[self.stage]
        if self.stage == 1:
            return target
        t = min(1.0, max(0.0, (step - self.unlock_step) / self.ramp_steps))
        return tuple((1.0 - t) * p + t * q for p, q in zip(self.prev_probs, target))  # type: ignore[return-value]


def split_lang_qa_targets(batch: list[tuple[dict, list[int]]], device: torch.device | None = None):
    """Collate batch and split token targets into language/prompt vs QA answer spans (including <eos>)."""
    bx, by_all = t2t.collate_records(batch, device=device)
    by_lang = by_all.clone()
    by_qa = torch.full_like(by_all, -100)
    for r_idx, (rec, ids) in enumerate(batch):
        ast = rec.get('answer_start_tok')
        if ast is not None:
            L = len(ids)
            by_lang[r_idx, ast:L] = -100
            by_qa[r_idx, ast:L] = by_all[r_idx, ast:L]
    return bx, by_lang, by_qa


def decoupled_v3_step(net, opt: torch.optim.Optimizer, batch: list[tuple[dict, list[int]]],
                      smoothing: float = 0.0, qa_weight: float = QA_WEIGHT) -> tuple[float, float, bool, bool]:
    """Exact single-forward decoupled gradient clipping across language/prompt and QA answer spans."""
    dev = model_device(net)
    bx, by_lang, by_qa = split_lang_qa_targets(batch, device=dev)
    v_lang = by_lang != -100
    v_qa = by_qa != -100

    opt.zero_grad(set_to_none=True)
    logits = net.logits(net.encode(bx)[0][-1])

    loss_lang = F.cross_entropy(logits[v_lang], by_lang[v_lang], label_smoothing=smoothing)
    loss_lang.backward(retain_graph=bool(v_qa.any()))
    gn_lang = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
    g_lang = [p.grad.detach().clone() if p.grad is not None else None for p in net.parameters()]
    opt.zero_grad(set_to_none=True)

    loss_qa_val = 0.0
    gn_qa = 0.0
    if v_qa.any():
        loss_qa = F.cross_entropy(logits[v_qa], by_qa[v_qa], label_smoothing=smoothing)
        loss_qa.backward()
        gn_qa = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
        loss_qa_val = float(loss_qa.item())

    for p, gp in zip(net.parameters(), g_lang):
        if p.grad is None:
            p.grad = gp
        elif gp is not None:
            p.grad.mul_(qa_weight).add_(gp)
        else:
            p.grad.mul_(qa_weight)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
    opt.step()
    net.constrain()
    return float(loss_lang.item()), loss_qa_val, gn_lang > 1.0, gn_qa > 1.0


@torch.inference_mode()
def _greedy_exact_records(net, recs: list[tuple[dict, list[int]]]) -> list[bool]:
    dev = model_device(net)
    hits: list[bool] = []
    for s0 in range(0, len(recs), 64):
        chunk = recs[s0:s0 + 64]
        if not chunk:
            continue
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
            nxt = net.logits(st_k[-1][idx_t, lens_t - 1]).argmax(-1)
            preds[:, k] = nxt
            buf[idx_t, lens_t] = nxt
        preds_cpu = preds.cpu().tolist()
        for idx_r, (r, ids) in enumerate(chunk):
            ans_true = ids[r['answer_start_tok']:]
            ans_pred = preds_cpu[idx_r][:len(ans_true)]
            hits.append(ans_pred == list(ans_true))
    return hits


def _family_probe(net, recs: list[tuple[dict, list[int]]], max_families: int = 80) -> dict:
    flat = sampling.sample([item for item in recs if item[0]['prompt']], max_families=max_families)
    hits = _greedy_exact_records(net, flat)
    by_fam = defaultdict(list)
    for (r, _), ok in zip(flat, hits):
        by_fam[r['family_id']].append(ok)
    whole = sum(1 for v in by_fam.values() if all(v))
    exact = sum(sum(v) for v in by_fam.values())
    tot = sum(len(v) for v in by_fam.values())
    return dict(
        selection=sampling.counts(flat),
        families=len(by_fam),
        whole_families=whole,
        whole_rate=round(whole / max(1, len(by_fam)), 4),
        prompts=tot,
        exact=exact,
        exact_rate=round(exact / max(1, tot), 4),
    )


def _record_probe(net, recs: list[tuple[dict, list[int]]], max_recs: int = 80) -> dict:
    picked = sampling.sample(recs, max_records=max_recs)
    hits = _greedy_exact_records(net, picked)
    exact = sum(hits)
    return dict(selection=sampling.counts(picked), prompts=len(hits), exact=exact,
                exact_rate=round(exact / max(1, len(hits)), 4))


@torch.inference_mode()
def evaluate_track3(net, cal_batches, val_recs, tok: Tokenizer, strict: bool,
                    seen_tok_ids: set[int] | None = None) -> dict:
    res = t2t.evaluate_full(net, cal_batches, val_recs, tok, strict, seen_tok_ids=seen_tok_ids)
    math_recs = [(r, ids) for r, ids in val_recs if r['source'] == 'math_skills' and r['prompt']]
    drone_qa = [(r, ids) for r, ids in val_recs if r['source'] == 'domain_drone' and r['prompt']]
    ctrl_qa = [(r, ids) for r, ids in val_recs if r['source'] in ('domain_culinary', 'domain_astronomy') and r['prompt']]
    bind_s12 = [(r, ids) for r, ids in val_recs if r['source'] == 'binding' and r['stage'] in (1, 2)]
    bind_s34 = [(r, ids) for r, ids in val_recs if r['source'] == 'binding' and r['stage'] in (3, 4)]

    res['probes']['math_skills'] = _record_probe(net, math_recs, 80)
    res['probes']['domain_drone_qa'] = _record_probe(net, drone_qa, 80)
    res['probes']['domain_control_qa'] = _record_probe(net, ctrl_qa, 80)
    res['probes']['binding_s12'] = _family_probe(net, bind_s12, 80)
    res['probes']['binding_s34'] = _family_probe(net, bind_s34, 80)
    return res


def lr_at(step: int, total: int, peak_lr: float = PEAK_LR) -> float:
    warmup = min(WARMUP, max(1, total // 10))
    prog = max(0, step - warmup) / max(1, total - warmup)
    return peak_lr * min(1.0, step / warmup) * (0.55 + 0.45 * math.cos(math.pi * prog))


def run_experiment(arm: str, schedule: str, seed: int = 101, steps: int = STEPS,
                   qa_weight: float = QA_WEIGHT, smoothing: float | None = None,
                   out_dir: Path | None = None, resume_from: str | Path | None = None,
                   lr: float = PEAK_LR, start_stage: int = 1, tag: str = '',
                   batch_mode: str = 'standard', device: str = 'auto') -> dict:
    if schedule not in SCHEDULES:
        raise ValueError(f'Unknown schedule: {schedule}')
    if start_stage not in (1, 2, 3, 4):
        raise ValueError(f'Invalid start_stage: {start_stage}')
    if batch_mode not in ('standard', 'reasoning_boost'):
        raise ValueError(f'Unknown batch_mode: {batch_mode}')
    dev = resolve_device(device)
    configure_runtime(dev)
    target_dir = OUT if out_dir is None else Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{arm}__{schedule}_{tag}_s{seed}' if tag else f'{arm}__{schedule}_s{seed}'
    res_path = target_dir / f'{stem}.json'
    pt_path = target_dir / f'{stem}.pt'
    if res_path.exists() and json.loads(res_path.read_text()).get('steps') == steps:
        print(f'[skip] {stem}', flush=True)
        return json.loads(res_path.read_text())

    tok = Tokenizer.from_file(str(c3.DATA / 'tokenizer.json'))
    train_recs = c3.load_stage_records('train', (1, 2, 3, 4))
    val_recs, selection = sampling.prepare_evaluation(train_recs, c3.load_stage_records('val'))
    seen_tok_ids = {tid for _, ids in train_recs for tid in ids}
    pool = CorpusV3FamilyPool(train_recs)
    flat_recs = list(pool.flat)
    rng = random.Random(seed + 707 + (10000 if resume_from else 0))
    rng.shuffle(flat_recs)
    cal_batches = [t2t.collate_records(flat_recs[i:i + 48]) for i in range(0, min(len(flat_recs), 48 * 8), 48)]

    net, meta = t2a.build_arm(arm, seed, vocab=c3.VOCAB, length=c3.MAX_SEQ, layers=6)
    if resume_from is not None:
        ck = torch.load(Path(resume_from), map_location='cpu', weights_only=False)
        net.load_state_dict(ck['weights'])
        t2a.assert_effective_nonneg(net)
        print(f'[resume] {stem} loaded {resume_from}', flush=True)
    net.to(dev)
    meta['device'] = str(dev)
    if smoothing is None:
        smoothing = float(meta.get('smoothing', 0.0))
    meta['smoothing'] = smoothing
    meta['schedule'] = schedule
    meta['qa_weight'] = qa_weight if schedule != 'shuffled_coupled' else 1.0
    meta['peak_lr'] = lr
    meta['start_stage'] = start_stage
    if batch_mode != 'standard':
        meta['batch_mode'] = batch_mode
    if resume_from is not None:
        meta['resume_from'] = str(resume_from)
    if tag:
        meta['tag'] = tag
    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    ctrl = CurriculumController(schedule, steps)
    if start_stage > 1:
        ctrl.stage = start_stage
        ctrl.prev_probs = STAGE_TARGETS[start_stage]
        ctrl.unlock_step = 0

    cursor = 0
    history = []
    start = time.monotonic()
    ll_sum = lq_sum = 0.0
    n_log = lang_clips = qa_clips = toks_seen = 0
    step_gap = max(200, steps // 10)
    log_steps = {1, 100, steps} | set(range(step_gap, steps, step_gap))

    for step in range(1, steps + 1):
        cur_lr = lr_at(step, steps, lr)
        opt.param_groups[0]['lr'] = cur_lr
        probs = ctrl.stage_probs(step)

        if schedule == 'shuffled_coupled':
            if cursor + BATCH > len(flat_recs):
                rng.shuffle(flat_recs)
                cursor = 0
            chunk = flat_recs[cursor:cursor + BATCH]
            cursor += BATCH
            bx, by = t2t.collate_records(chunk, device=dev)
            opt.zero_grad(set_to_none=True)
            valid = by != -100
            logits = net.logits(net.encode(bx)[0][-1][valid])
            loss = F.cross_entropy(logits, by[valid], label_smoothing=smoothing)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True))
            opt.step()
            net.constrain()
            ll_val = float(loss.item())
            lq_val = ll_val
            lc, qc = gn > 1.0, False
            toks_seen += int(valid.sum())
        else:
            chunk = pool.sample_paired_batch(probs, step, rng, batch_mode=batch_mode)
            ll_val, lq_val, lc, qc = decoupled_v3_step(net, opt, chunk, smoothing=smoothing, qa_weight=qa_weight)
            ctrl.update_ema(lq_val)
            toks_seen += sum(len(ids) for _, ids in chunk)

        ll_sum += ll_val
        lq_sum += lq_val
        lang_clips += int(lc)
        qa_clips += int(qc)
        n_log += 1
        if step in log_steps:
            rec = dict(
                step=step,
                lang_ce=round(ll_sum / n_log, 4),
                qa_ce=round(lq_sum / n_log, 4),
                lr=round(cur_lr, 6),
                stage_probs=[round(p, 3) for p in probs],
                qa_ema=round(ctrl.qa_ema, 4) if ctrl.qa_ema is not None else None,
                tokens=toks_seen,
                seconds=round(time.monotonic() - start, 2),
            )
            history.append(rec)
            print(f'[T3 {stem}] step={step} l_ce={rec["lang_ce"]:.4f} q_ce={rec["qa_ce"]:.4f} '
                  f'p={rec["stage_probs"]} t={rec["seconds"]}s', flush=True)
            ll_sum = lq_sum = 0.0
            n_log = 0

    t2a.assert_effective_nonneg(net)
    eval_res = evaluate_track3(net, cal_batches, val_recs, tok, meta['strict'], seen_tok_ids=seen_tok_ids)
    elapsed = round(time.monotonic() - start, 2)
    out_obj = dict(
        meta=meta,
        schedule=schedule,
        steps=steps,
        batch_size=BATCH,
        smoothing=smoothing,
        qa_weight=meta['qa_weight'],
        tokens_seen=toks_seen,
        lang_clip_rate=round(lang_clips / steps, 4),
        qa_clip_rate=round(qa_clips / steps, 4),
        unlock_events=ctrl.unlock_events,
        elapsed_seconds=elapsed,
        history=history,
        selection=selection,
        eval=eval_res,
        torch=str(torch.__version__),
    )
    save_checkpoint(pt_path, meta, net)
    write_json(res_path, out_obj)
    pr = eval_res['probes']
    print(f'[DONE T3 {stem}] ppl={eval_res["overall_ppl"]} seen={eval_res["seen_tok_ppl"]} '
          f'rank={eval_res["l6_rank"]} drone={eval_res["domain_drone_nll"]} '
          f'bind={pr["binding"]["whole_families"]}/{pr["binding"]["families"]} '
          f'belief={pr["belief"]["whole_families"]}/{pr["belief"]["families"]} '
          f'core={pr["cognitive_core"]["whole_families"]}/{pr["cognitive_core"]["families"]} '
          f'math={pr["math_skills"]["exact"]}/{pr["math_skills"]["prompts"]} t={elapsed}s', flush=True)
    return out_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=t2a.ARMS, required=True)
    parser.add_argument('--schedule', choices=SCHEDULES, required=True)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--qa-weight', type=float, default=QA_WEIGHT)
    parser.add_argument('--smoothing', type=float, default=None)
    parser.add_argument('--resume-from', type=str, default=None)
    parser.add_argument('--lr', type=float, default=PEAK_LR)
    parser.add_argument('--start-stage', type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--batch-mode', choices=('standard', 'reasoning_boost'), default='standard')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    run_experiment(args.arm, args.schedule, seed=args.seed, steps=args.steps,
                   qa_weight=args.qa_weight, smoothing=args.smoothing,
                   resume_from=args.resume_from, lr=args.lr,
                   start_stage=args.start_stage, tag=args.tag, batch_mode=args.batch_mode,
                   device=args.device)


if __name__ == '__main__':
    main()
