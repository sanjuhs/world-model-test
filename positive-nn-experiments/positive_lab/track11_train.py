"""Track 11 real-English trainer with 3-stage curriculum, progressive layer growth
(`grow_layers_v2_`), and LayerSkip early-exit supervision.

Stage schedule (default curriculum enabled; override with --no-curriculum):
  - Stage 1 (0–20% steps): 60% stage1_easy + 40% general_edu, seq=256, active=L//2
  - Stage 2 (20–75% steps): 65% general_edu + 12% medicine + 12% aerospace + 11% astrophysics,
    seq=512, progressive growth L//2 -> 3L//4 -> L with linear layer_scale warmup (0.08 -> 1.0)
  - Stage 3 (75–100% steps): 55% general_edu + 10% med + 10% aero + 10% astro + 15% reasoning,
    seq=512, cosine LR decay to 0.1 * lr
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .gpu_utils import configure_runtime, resolve_device
from .progression import RUNS, write_json
from .track11_real_arch import CR_PRESETS, assert_strict_v2_nonneg, build_t11_model, grow_layers_v2_
from .track11_state import load_resume, runtime_identity, save_resume, save_weights

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / 'curriculum' / 'real_corpus' / 'smoke'
OUT_DIR = RUNS / 'track11'
EVAL_SEED = 31415


def evaluation_starts(token_count: int, seq_len: int, window_count: int) -> list[int]:
    """Draw disjoint prediction windows, using every full window on a small shard."""
    if seq_len < 1 or window_count < 1 or token_count <= seq_len:
        raise ValueError('Need a positive window count, context length and at least one full prediction window')
    candidates = range(0, token_count - seq_len, seq_len)
    return sorted(random.Random(EVAL_SEED).sample(candidates, min(window_count, len(candidates))))


class MemmapSlicePool:
    def __init__(self, corpus_dir: Path, split: str, slices: list[str]):
        self.arrays: dict[str, np.memmap] = {}
        for sl in slices:
            p = corpus_dir / f'{split}_{sl}.bin'
            if not p.is_file():
                raise FileNotFoundError(p)
            if not p.stat().st_size or p.stat().st_size % 2:
                raise ValueError(f'Invalid uint16 shard: {p}')
            self.arrays[sl] = np.memmap(p, dtype='<u2', mode='r')
        if not self.arrays:
            raise FileNotFoundError(f'No {split}_*.bin shards found in {corpus_dir}')

    def require_slice(self, sl: str, seq_len: int) -> np.memmap:
        if sl not in self.arrays or len(self.arrays[sl]) <= seq_len:
            raise ValueError(f'Missing or short slice {sl!r}: need at least {seq_len + 1} tokens')
        return self.arrays[sl]

    def evaluation_batches(self, sl: str, batch_size: int, seq_len: int, window_count: int,
                           device: torch.device):
        arr = self.require_slice(sl, seq_len)
        starts = evaluation_starts(len(arr), seq_len, window_count)
        for i in range(0, len(starts), batch_size):
            windows = np.stack([arr[s:s + seq_len + 1] for s in starts[i:i + batch_size]])
            tokens = torch.from_numpy(windows.astype(np.int64)).to(device, non_blocking=True)
            yield tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

    def sample_batch(self, weights: dict[str, float], batch_size: int, seq_len: int,
                     rng: random.Random, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        for sl, weight in weights.items():
            if weight > 0:
                self.require_slice(sl, seq_len)
        total = sum(weights.values())
        if total <= 0 or any(w < 0 for w in weights.values()):
            raise ValueError('Sampling weights must be nonnegative with a positive sum')
        chosen = rng.choices(list(weights), weights=[w / total for w in weights.values()], k=batch_size)
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)
        for i, sl in enumerate(chosen):
            arr = self.arrays[sl]
            # Preserve the historical sampling range for replay of archived schedules.
            st = rng.randint(0, max(0, len(arr) - seq_len - 2))
            seg = np.asarray(arr[st:st + seq_len + 1], dtype=np.int64)
            xs[i] = seg[:-1]
            ys[i] = seg[1:]
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


def load_verified_corpus(corpus_dir: Path, split: str = 'val') -> tuple[dict, MemmapSlicePool, MemmapSlicePool, dict]:
    """Read only training and the requested evaluation split. Flag unpinned legacy inputs."""
    if split not in ('val', 'test'):
        raise ValueError('Evaluation split must be val or test')
    raw = (corpus_dir / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    tok_sha = hashlib.sha256((corpus_dir / manifest['tokenizer']).read_bytes()).hexdigest()
    if 'tokenizer_sha256' in manifest and tok_sha != manifest['tokenizer_sha256']:
        raise ValueError('Tokenizer SHA-256 mismatch')
    slices = manifest['slices']
    train_pool = MemmapSlicePool(corpus_dir, 'train', slices)
    eval_pool = MemmapSlicePool(corpus_dir, split, slices)
    hashes, lengths = {}, {}
    for prefix, pool in (('train', train_pool), (split, eval_pool)):
        for sl, arr in pool.arrays.items():
            key = f'{prefix}_{sl}'
            hashes[key] = hashlib.sha256(arr).hexdigest()
            lengths[key] = len(arr)
            if 'shards' in manifest:
                saved = manifest['shards'].get(key, {})
                if lengths[key] != saved.get('tokens') or hashes[key] != saved.get('sha256'):
                    raise ValueError(f'Shard length or SHA-256 mismatch for {key}')
    identity = dict(
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        tokenizer_sha256=tok_sha, tokenizer_manifest_verified='tokenizer_sha256' in manifest,
        shard_sha256=hashes, shard_tokens=lengths, shards_manifest_verified='shards' in manifest,
    )
    return manifest, train_pool, eval_pool, identity


def perplexity(mean_nll: float) -> float:
    if not math.isfinite(mean_nll):
        raise ValueError('Non-finite evaluation loss')
    return round(math.exp(min(20.0, mean_nll)), 4)


def _eval_val_ppl(net: torch.nn.Module, pool: MemmapSlicePool, seq_len: int,
                  device: torch.device, use_bf16: bool, windows_per_slice: int = 128,
                  batch_size: int = 8, active_layers: int | None = None,
                  layer_scales: list[float] | None = None,
                  skip_scales: list[float] | None = None,
                  strict: bool = False,
                  amp_dtype: torch.dtype = torch.bfloat16) -> dict[str, float]:
    net.eval()
    out = {}
    with torch.inference_mode():
        for sl in sorted(pool.arrays.keys()):
            tot_nll, tot_tok = 0.0, 0
            for bx, by in pool.evaluation_batches(sl, batch_size, seq_len, windows_per_slice, device):
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=use_bf16):
                    if strict:
                        states = net.encode_partial(
                            bx, active_layers=active_layers,
                            layer_scales=layer_scales, skip_scales=skip_scales,
                        )
                    else:
                        states = net.encode_partial(
                            bx, active_layers=active_layers,
                            layer_scales=layer_scales,
                        )
                    logits = net.logits(states[-1]).float()
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), by.reshape(-1), reduction='sum')
                tot_nll += float(loss.item())
                tot_tok += int(by.numel())
            out[sl] = perplexity(tot_nll / tot_tok)
    net.train()
    return out


def _lr_at_step(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, prog))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def train_t11(
    arm: str,
    corpus_dir: Path,
    steps: int = 1200,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float | None = None,
    scalar_lr_mult: float | None = None,
    seed: int = 101,
    curriculum: bool = True,
    use_bf16: bool = True,
    layerskip_weight: float = 0.15,
    smoothing: float = 0.0,
    tag: str = '',
    device: str = 'auto',
    out_dir: Path | None = None,
    save_every: int = 0,
    log_every: int = 50,
    eval_every: int = 200,
    seq_s1: int = 256,
    seq_s2: int = 512,
    cr_preset: str = '',
    grow2_frac: float = 0.45,
    ls_warmup_max: int = 400,
    grown_lr_boost: float = 1.0,
    resume_from: Path | None = None,
    allow_gpu_change: bool = False,
) -> dict:
    if allow_gpu_change and resume_from is None:
        raise ValueError('--allow-gpu-change requires --resume-from')
    if min(steps, batch_size, grad_accum, log_every, seq_s1, seq_s2) <= 0:
        raise ValueError('Steps, batch size, accumulation, log interval and sequence lengths must be positive')
    dev = resolve_device(device)
    configure_runtime(dev)
    if use_bf16 and dev.type == 'cuda':
        cap_major = torch.cuda.get_device_capability(dev)[0]
        native_bf16 = bool(cap_major >= 8 and torch.cuda.is_bf16_supported())
        amp_ok = True
        amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    else:
        amp_ok = False
        amp_dtype = torch.float32
    scaler = torch.amp.GradScaler('cuda', enabled=(amp_ok and amp_dtype == torch.float16))
    target_dir = OUT_DIR if out_dir is None else Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    manifest, train_pool, val_pool, identity = load_verified_corpus(corpus_dir)
    vocab = int(manifest['vocab_size'])

    cr_cfg = CR_PRESETS[cr_preset]
    net, meta = build_t11_model(arm, seed=seed, vocab=vocab, max_seq=512, use_triton=True, cr_cfg=cr_cfg)
    meta.update(corpus_identity=identity, sampler='global_batch_v1', eval_seed=EVAL_SEED,
                seq_s1=seq_s1, seq_s2=seq_s2, interim_val_windows=32, final_val_windows=128)
    net.to(dev)
    total_layers = meta['layers']
    l_half = max(2, total_layers // 2)
    l_threeq = max(l_half + 1, (3 * total_layers) // 4)

    if lr is None:
        base_lr = 3.5e-3 if meta['strict'] else 8e-4
    else:
        base_lr = float(lr)
    s_mult = (3.0 if meta['strict'] else 1.0) if scalar_lr_mult is None else float(scalar_lr_mult)
    scalar_names = ('temperature', 'bias', 'att_gate', 'mlp_gate', 'b_inh')
    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
    for pname, param in net.named_parameters():
        if not param.requires_grad:
            continue
        is_scalar = any(pname == sn or pname.endswith('.' + sn) for sn in scalar_names)
        tier = 'base'
        if pname.startswith('layers.'):
            parts = pname.split('.', 2)
            if len(parts) >= 2 and parts[1].isdigit():
                lidx = int(parts[1])
                if lidx >= l_threeq:
                    tier = 'grow2'
                elif lidx >= l_half:
                    tier = 'grow1'
        buckets.setdefault((tier, is_scalar), []).append(param)
    param_groups = []
    for tier in ('base', 'grow1', 'grow2'):
        for is_scalar in (False, True):
            ps = buckets.get((tier, is_scalar))
            if not ps:
                continue
            mult = s_mult if is_scalar else 1.0
            wd = 0.0 if (meta['strict'] or is_scalar) else 0.05
            param_groups.append({'params': ps, 'lr': base_lr * mult, 'lr_mult': mult, 'tier': tier, 'weight_decay': wd})
    if dev.type == 'cuda':
        try:
            opt = torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95), fused=True)
        except TypeError:
            opt = torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95))

    s1_end = int(round(0.20 * steps))
    grow1_step = s1_end + 1
    grow2_step = int(round(grow2_frac * steps))
    s2_end = int(round(0.75 * steps))
    ls_warmup = max(20, min(ls_warmup_max, steps // 10))
    boost_steps = max(40, min(1000, steps // 8))
    warmup_steps = max(20, min(300, steps // 20))

    w_s1 = dict(stage1_easy=0.60, general_edu=0.40)
    w_s2 = dict(general_edu=0.65, domain_medicine=0.12, domain_aerospace=0.12, domain_astrophysics=0.11)
    w_s3 = dict(general_edu=0.55, domain_medicine=0.10, domain_aerospace=0.10, domain_astrophysics=0.10, stage3_reasoning=0.15)
    w_flat = dict(stage1_easy=0.15, general_edu=0.48, domain_medicine=0.10, domain_aerospace=0.10, domain_astrophysics=0.09, stage3_reasoning=0.08)

    run_name = f'{arm}{"_" + tag if tag else ""}{"" if curriculum else "_nocurr"}_s{seed}'
    resume_path = target_dir / f'{run_name}.resume.pt'
    if (target_dir / f'{run_name}.json').exists() or (target_dir / f'{run_name}.pt').exists():
        raise FileExistsError(f'Run {run_name} exists. Choose a new --tag or --out-dir.')
    if resume_path.exists() and (resume_from is None or Path(resume_from).resolve() != resume_path.resolve()):
        raise FileExistsError(f'Unfinished run {run_name} exists. Use --resume-from {resume_path} or a new directory.')
    config = dict(
        **meta, run_name=run_name, curriculum=curriculum, bf16=amp_ok, amp_dtype=str(amp_dtype),
        steps=steps, batch_size=batch_size, grad_accum=grad_accum, base_lr=base_lr,
        scalar_lr_mult=s_mult, layerskip_weight=layerskip_weight, smoothing=smoothing,
        cr_preset=cr_preset, grow2_frac=grow2_frac, ls_warmup_max=ls_warmup_max,
        grown_lr_boost=grown_lr_boost, eval_every=eval_every, log_every=log_every,
        runtime=runtime_identity(dev), fused_optimizer=bool(opt.defaults.get('fused')),
    )
    layer_scales = [1.0] * total_layers
    skip_scales = [0.0] * total_layers
    active_layers = l_half if curriculum else total_layers
    rng = random.Random(seed * 1009 + 17)

    history, validation_history, skipped_updates = [], [], []
    gpu_changes = []
    tokens_seen, last_step, prior_elapsed = 0, 0, 0.0
    if resume_from is not None:
        progress = load_resume(Path(resume_from), config, net, opt, scaler, rng,
                               allow_gpu_change=allow_gpu_change)
        gpu_changes = progress.get('gpu_changes', [])
        last_step, tokens_seen = progress['step'], progress['tokens_seen']
        active_layers = progress['active_layers']
        layer_scales, skip_scales = progress['layer_scales'], progress['skip_scales']
        history, validation_history = progress['history'], progress['validation_history']
        skipped_updates, prior_elapsed = progress['skipped_updates'], progress['elapsed']
        print(f'[RESUME {run_name}] completed step {last_step}, next step {last_step + 1}', flush=True)
    # Provenance travels with results and progress, outside the strict run config.
    provenance = {'gpu_changes': gpu_changes} if gpu_changes else {}
    t0 = time.monotonic() - prior_elapsed
    print(f'[T11 START {run_name}] params={meta["parameters"]:,} strict={meta["strict"]} '
          f'semi={meta["semi"]} cr={cr_preset or "default"} amp={amp_dtype if amp_ok else "fp32"} '
          f'curr={curriculum} steps={steps} lr={base_lr} g2={grow2_frac} gboost={grown_lr_boost}', flush=True)

    net.train()
    for step in range(last_step + 1, steps + 1):
        # Progressive layer growth transitions (only when curriculum=True).
        if curriculum and step == grow1_step and active_layers < l_threeq:
            grow_layers_v2_(net, active_layers, l_threeq)
            for idx in range(active_layers, l_threeq):
                layer_scales[idx] = 0.08
                skip_scales[idx] = 0.92 if meta['strict'] else 0.0
            active_layers = l_threeq
            print(f'  [GROW {run_name}] step={step} -> L={active_layers} (warmup {ls_warmup} steps)', flush=True)
        elif curriculum and step == grow2_step and active_layers < total_layers:
            grow_layers_v2_(net, active_layers, total_layers)
            for idx in range(active_layers, total_layers):
                layer_scales[idx] = 0.08
                skip_scales[idx] = 0.92 if meta['strict'] else 0.0
            active_layers = total_layers
            print(f'  [GROW {run_name}] step={step} -> L={active_layers} (warmup {ls_warmup} steps)', flush=True)

        if curriculum:
            if step >= grow1_step and step < grow1_step + ls_warmup:
                frac = (step - grow1_step + 1) / ls_warmup
                for idx in range(l_half, l_threeq):
                    layer_scales[idx] = 0.08 + 0.92 * frac
                    skip_scales[idx] = (1.0 - layer_scales[idx]) if meta['strict'] else 0.0
            elif step >= grow1_step + ls_warmup:
                for idx in range(l_half, l_threeq):
                    layer_scales[idx] = 1.0
                    skip_scales[idx] = 0.0
            if step >= grow2_step and step < grow2_step + ls_warmup:
                frac = (step - grow2_step + 1) / ls_warmup
                for idx in range(l_threeq, total_layers):
                    layer_scales[idx] = 0.08 + 0.92 * frac
                    skip_scales[idx] = (1.0 - layer_scales[idx]) if meta['strict'] else 0.0
            elif step >= grow2_step + ls_warmup:
                for idx in range(l_threeq, total_layers):
                    layer_scales[idx] = 1.0
                    skip_scales[idx] = 0.0

            if step <= s1_end:
                weights, seq_len, stage = w_s1, seq_s1, 1
            elif step <= s2_end:
                weights, seq_len, stage = w_s2, seq_s2, 2
            else:
                weights, seq_len, stage = w_s3, seq_s2, 3
        else:
            weights, seq_len, stage = w_flat, seq_s2, 0

        cur_lr = _lr_at_step(step, steps, base_lr, warmup_steps)
        tier_boost = {'base': 1.0, 'grow1': 1.0, 'grow2': 1.0}
        if curriculum and grown_lr_boost > 1.0:
            if grow1_step <= step < grow1_step + boost_steps:
                tier_boost['grow1'] = 1.0 + (grown_lr_boost - 1.0) * 0.5 * (1.0 + math.cos(math.pi * (step - grow1_step) / boost_steps))
            if grow2_step <= step < grow2_step + boost_steps:
                tier_boost['grow2'] = 1.0 + (grown_lr_boost - 1.0) * 0.5 * (1.0 + math.cos(math.pi * (step - grow2_step) / boost_steps))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr * pg.get('lr_mult', 1.0) * tier_boost[pg.get('tier', 'base')]

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        # Draw a global batch once so changing the microbatch partition preserves the stream.
        xs, ys = train_pool.sample_batch(weights, batch_size * grad_accum, seq_len, rng, dev)
        for bx, by in zip(xs.split(batch_size), ys.split(batch_size)):
            tokens_seen += int(bx.numel())
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_ok):
                if meta['strict']:
                    states = net.encode_partial(bx, active_layers=active_layers, layer_scales=layer_scales, skip_scales=skip_scales)
                else:
                    states = net.encode_partial(bx, active_layers=active_layers, layer_scales=layer_scales)
                final_logits = net.logits(states[-1]).float()
            loss_main = F.cross_entropy(
                final_logits.reshape(-1, vocab), by.reshape(-1), label_smoothing=smoothing,
            )
            loss = loss_main
            if curriculum and layerskip_weight > 0.0 and active_layers > l_half:
                exits = [l_half - 1]
                if active_layers > l_threeq:
                    exits.append(l_threeq - 1)
                ls_loss = 0.0
                for ex in exits:
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=amp_ok):
                        ex_logits = net.logits(states[ex]).float()
                    ls_loss = ls_loss + F.cross_entropy(
                        ex_logits.reshape(-1, vocab), by.reshape(-1), label_smoothing=smoothing,
                    )
                loss = loss_main + layerskip_weight * (ls_loss / len(exits))

            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {step} for {run_name}: {float(loss.item())}')
            scaler.scale(loss / grad_accum).backward()
            step_loss += float(loss_main.item()) / grad_accum

        scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
        if math.isfinite(grad_norm):
            scaler.step(opt)
            net.constrain()
        else:
            skipped_updates.append(dict(step=step, reason='nonfinite_grad_norm', scale=scaler.get_scale()))
            print(f'[SKIP {run_name}] non-finite gradient norm at step {step}', flush=True)
        # Even a skipped FP16 step must update the scaler using the recorded overflow.
        scaler.update()

        if step == 1 or step % log_every == 0 or step == steps:
            elapsed = time.monotonic() - t0
            tok_s = tokens_seen / max(1e-6, elapsed)
            print(f'[T11 {run_name}] step={step}/{steps} st={stage} L={active_layers} T={seq_len} '
                  f'loss={step_loss:.4f} lr={cur_lr:.5f} tok/s={tok_s:,.0f} t={elapsed:.1f}s', flush=True)
            history.append(dict(step=step, stage=stage, active_layers=active_layers, seq_len=seq_len,
                                loss=round(step_loss, 5), lr=round(cur_lr, 6), tok_s=round(tok_s, 1),
                                grad_norm=grad_norm if math.isfinite(grad_norm) else None,
                                skipped_updates=len(skipped_updates),
                                tokens_seen=tokens_seen, elapsed_s=round(elapsed, 2)))
            if meta['strict']:
                capped = [layer.mlp_gate.detach() >= layer.gate_max for layer in net.layers[:active_layers]]
                history[-1]['mlp_gate_cap_fraction'] = float(torch.cat(capped).float().mean())

        if eval_every > 0 and (step % eval_every == 0) and step < steps:
            vppl = _eval_val_ppl(
                net, val_pool, seq_s2, dev, amp_ok, windows_per_slice=meta['interim_val_windows'], batch_size=batch_size,
                active_layers=active_layers, layer_scales=layer_scales,
                skip_scales=skip_scales, strict=bool(meta['strict']), amp_dtype=amp_dtype,
            )
            validation_history.append(dict(step=step, active_layers=active_layers, val_ppl=vppl))
            print(f'  [VAL {run_name} @ {step}] {vppl}', flush=True)

        if save_every > 0 and step % save_every == 0 and step < steps:
            save_resume(resume_path, config, net, opt, scaler, rng, dict(
                step=step, stage=stage, active_layers=active_layers, layer_scales=layer_scales,
                skip_scales=skip_scales, tokens_seen=tokens_seen, elapsed=time.monotonic() - t0,
                history=history, validation_history=validation_history, skipped_updates=skipped_updates,
                **provenance,
            ))
            save_weights(target_dir / f'{run_name}_step{step}.pt', {**config, **provenance, 'step': step}, net)

    if len(skipped_updates) == steps:
        raise RuntimeError('No optimizer step completed')
    assert_strict_v2_nonneg(net)
    final_val_ppl = _eval_val_ppl(net, val_pool, seq_s2, dev, amp_ok, windows_per_slice=meta['final_val_windows'],
                                  batch_size=batch_size, amp_dtype=amp_dtype)
    elapsed = round(time.monotonic() - t0, 2)
    avg_tok_s = round(tokens_seen / max(1e-6, elapsed), 1)
    ckpt_path = target_dir / f'{run_name}.pt'
    run_meta = {
        **config,
        **provenance,
        'optimizer_updates': steps - len(skipped_updates),
        'tokens_seen': tokens_seen,
        'avg_tok_s': avg_tok_s,
        'corpus_dir': str(corpus_dir),
    }
    save_weights(ckpt_path, run_meta, net)
    res = dict(
        run_name=run_name,
        meta=run_meta,
        val_ppl=final_val_ppl,
        elapsed_seconds=elapsed,
        tokens_seen=tokens_seen,
        avg_tok_s=avg_tok_s,
        history=history,
        validation_history=validation_history,
        skipped_updates=skipped_updates,
        ckpt=str(ckpt_path),
    )
    write_json(target_dir / f'{run_name}.json', res)
    print(f'[DONE T11 {run_name}] tok/s={avg_tok_s:,.0f} tokens={tokens_seen:,} val_ppl={final_val_ppl} t={elapsed:.1f}s', flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description='Track 11 real-English curriculum trainer.')
    parser.add_argument('--arm', type=str, required=True)
    parser.add_argument('--corpus-dir', type=str, default=str(DEFAULT_CORPUS))
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--scalar-lr-mult', type=float, default=None)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--no-curriculum', action='store_true')
    parser.add_argument('--no-bf16', action='store_true')
    parser.add_argument('--layerskip-weight', type=float, default=0.15)
    parser.add_argument('--smoothing', type=float, default=0.0)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--save-every', type=int, default=0)
    parser.add_argument('--resume-from', type=Path, help='Restore an interrupted run from its .resume.pt file')
    parser.add_argument('--allow-gpu-change', action='store_true',
                        help='Allow --resume-from on another CUDA GPU with automatic FP16/BF16 selection. '
                             'Numerical results may differ.')
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--eval-every', type=int, default=200)
    parser.add_argument('--seq-s1', type=int, default=256)
    parser.add_argument('--seq-s2', type=int, default=512)
    parser.add_argument('--cr-preset', type=str, default='', choices=('', 'v22', 'v24a', 'v24b', 'v24c', 'v24d', 'v25a'))
    parser.add_argument('--grow2-frac', type=float, default=0.45)
    parser.add_argument('--ls-warmup-max', type=int, default=400)
    parser.add_argument('--grown-lr-boost', type=float, default=1.0)
    parser.add_argument('--out-dir', type=str, default=str(OUT_DIR))
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    if args.allow_gpu_change and args.resume_from is None:
        parser.error('--allow-gpu-change requires --resume-from')

    train_t11(
        arm=args.arm,
        corpus_dir=Path(args.corpus_dir),
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        scalar_lr_mult=args.scalar_lr_mult,
        seed=args.seed,
        curriculum=(not args.no_curriculum),
        use_bf16=(not args.no_bf16),
        layerskip_weight=args.layerskip_weight,
        smoothing=args.smoothing,
        tag=args.tag,
        save_every=args.save_every,
        resume_from=args.resume_from,
        allow_gpu_change=args.allow_gpu_change,
        log_every=args.log_every,
        eval_every=args.eval_every,
        seq_s1=args.seq_s1,
        seq_s2=args.seq_s2,
        cr_preset=args.cr_preset,
        grow2_frac=args.grow2_frac,
        ls_warmup_max=args.ls_warmup_max,
        grown_lr_boost=args.grown_lr_boost,
        out_dir=Path(args.out_dir),
        device=args.device,
    )


if __name__ == '__main__':
    main()
