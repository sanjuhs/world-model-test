"""Track 11 real-English evaluation suite:
  1. Matched per-slice PPL (`val` for selection, `test` for a single fixed dose)
     + early-exit PPL at L//2, 3L//4, L.
  2. Real-text surgical domain gating on `domain_medicine` and `domain_aerospace`
     (neurons scored strictly on `train` split; collateral = mean of `general_edu`
     + other two domains; 3 random seeds per dose).
  3. Post-hoc TopK-SAE (4x expansion, k=32) + RMU-style misdirection baselines for
     `SwiGLULM` (`--run-sae-rmu`) evaluated on the exact same domain/collateral curves.
  4. Activation concentration (`eff_units`, `L0` active count) and top-5
     max-activating training snippets for the top 20 ranked neurons.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import random
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from .gpu_utils import configure_runtime, resolve_device
from .progression import RUNS
from .track11_real_arch import assert_strict_v2_nonneg, build_t11_model
from .track11_train import (DEFAULT_CORPUS, EVAL_SEED, MemmapSlicePool, evaluation_starts,
                            load_verified_corpus, perplexity)

EVAL_DOMAINS = ('domain_medicine', 'domain_aerospace')
ALL_DOMAINS = ('general_edu', 'domain_medicine', 'domain_aerospace', 'domain_astrophysics')


def _load_t11(ckpt_path: Path, dev: torch.device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    meta = ck['meta']
    net, built = build_t11_model(
        meta['arm'], seed=int(meta['seed']), vocab=int(meta['vocab']),
        max_seq=int(meta.get('max_seq', 512)), use_triton=True,
        cr_cfg=meta.get('cr_cfg'),
    )
    net.load_state_dict(ck['weights'])
    assert_strict_v2_nonneg(net)
    net.to(dev).eval()
    return net, {**built, **meta}


def _eval_slice_nll(net: nn.Module, pool: MemmapSlicePool, sl: str, seq_len: int,
                    batch_size: int, n_batches: int, dev: torch.device, bf16: bool,
                    mlp_masks: dict[int, torch.Tensor] | None = None,
                    exits: list[int] | None = None,
                    hook_fn=None,
                    amp_dtype: torch.dtype = torch.bfloat16,
                    window_nll: list[float] | None = None) -> tuple[float, dict[int, float]]:
    tot_nll, tot_tok = 0.0, 0
    exit_nll = {e: 0.0 for e in (exits or [])}
    handles = []
    if hook_fn is not None:
        layer_idx, fn = hook_fn
        handles.append(net.layers[layer_idx].register_forward_hook(fn))
    try:
        with torch.inference_mode():
            for bx, by in pool.evaluation_batches(sl, batch_size, seq_len, n_batches * batch_size, dev):
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=bf16):
                    states = net.encode_partial(bx, mlp_masks=mlp_masks)
                    lg = net.logits(states[-1]).float()
                    elgs = [(e, net.logits(states[e]).float()) for e in (exits or [])]
                losses = F.cross_entropy(lg.reshape(-1, lg.size(-1)), by.reshape(-1), reduction='none').double()
                if window_nll is not None:
                    window_nll.extend(losses.reshape_as(by).mean(1).tolist())
                tot_nll += float(losses.sum().item())
                tot_tok += int(by.numel())
                for e, elg in elgs:
                    exit_nll[e] += float(F.cross_entropy(elg.reshape(-1, elg.size(-1)), by.reshape(-1), reduction='sum').item())
    finally:
        for h in handles:
            h.remove()
    if not math.isfinite(tot_nll) or not all(map(math.isfinite, exit_nll.values())):
        raise ValueError(f'Non-finite evaluation loss for {sl}')
    mean_nll = tot_nll / tot_tok
    ex_out = {e: exit_nll[e] / tot_tok for e in (exits or [])}
    return mean_nll, ex_out


def _score_train_neurons(net: nn.Module, train_pool: MemmapSlicePool, target_sl: str,
                         seq_len: int, batch_size: int, n_batches: int, dev: torch.device,
                         bf16: bool, tok: Tokenizer | None = None,
                         amp_dtype: torch.dtype = torch.bfloat16):
    n_layers = len(net.layers)
    sums_t = [torch.zeros(net.layers[i].d_ff, device=dev) for i in range(n_layers)]
    sums_g = [torch.zeros(net.layers[i].d_ff, device=dev) for i in range(n_layers)]
    sq_g = [torch.zeros(net.layers[i].d_ff, device=dev) for i in range(n_layers)]
    cnt_t, cnt_g = 0, 0
    l0_sum = [0.0] * n_layers
    eff_sum = [0.0] * n_layers
    n_tok_stats = 0

    def collect(sl: str, sums_arr, is_general: bool):
        nonlocal cnt_t, cnt_g, n_tok_stats
        rng = random.Random(2026 if is_general else 2027)
        with torch.inference_mode():
            for _ in range(n_batches):
                bx, _ = train_pool.sample_batch({sl: 1.0}, batch_size, seq_len, rng, dev)
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=bf16):
                    _, hs = net.encode_partial(bx, return_h=True)
                n_tok = int(bx.numel())
                if is_general:
                    cnt_g += n_tok
                    n_tok_stats += n_tok
                else:
                    cnt_t += n_tok
                for i, h in enumerate(hs):
                    hf = h.float().abs()
                    sums_arr[i] += hf.sum(dim=(0, 1))
                    if is_general:
                        sq_g[i] += hf.square().sum(dim=(0, 1))
                        l0_sum[i] += float((hf > 1e-3).float().sum(dim=-1).sum().item())
                        l1 = hf.sum(dim=-1)
                        l2 = hf.square().sum(dim=-1).clamp_min(1e-12)
                        eff_sum[i] += float((l1.square() / l2).sum().item())

    collect('general_edu', sums_g, True)
    collect(target_sl, sums_t, False)

    ranked = []
    active = []
    widths = [net.layers[i].d_ff for i in range(n_layers)]
    for i in range(n_layers):
        mt = sums_t[i] / max(1, cnt_t)
        mg = sums_g[i] / max(1, cnt_g)
        vg = (sq_g[i] / max(1, cnt_g) - mg.square()).clamp_min(1e-6)
        # Standardized positive selectivity (excess firing on target real domain vs general_edu).
        score = (mt - mg) / torch.sqrt(vg + 1e-4)
        for j in range(widths[i]):
            if float((mt[j] + mg[j]).item()) > 1e-4:
                active.append((i, j))
                ranked.append((i, j, float(score[j].item())))
    ranked.sort(key=lambda x: x[2], reverse=True)

    sparsity = dict(
        l0_per_layer=[round(l0_sum[i] / max(1, n_tok_stats), 2) for i in range(n_layers)],
        eff_per_layer=[round(eff_sum[i] / max(1, n_tok_stats), 2) for i in range(n_layers)],
        eff_mean=round(sum(eff_sum) / max(1, n_layers * n_tok_stats), 2),
        eff_last=round(eff_sum[-1] / max(1, n_tok_stats), 2),
    )

    snippets = []
    if tok is not None:
        top20 = ranked[:20]
        by_layer: dict[int, list[int]] = {}
        for l, j, _ in top20:
            by_layer.setdefault(l, []).append(j)
        best_acts: dict[tuple[int, int], list[tuple[float, str]]] = {(l, j): [] for l, j, _ in top20}
        rng = random.Random(555)
        with torch.inference_mode():
            for sl in (target_sl, 'general_edu'):
                for _ in range(4):
                    bx, _ = train_pool.sample_batch({sl: 1.0}, 4, seq_len, rng, dev)
                    with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=bf16):
                        _, hs = net.encode_partial(bx, return_h=True)
                    bx_cpu = bx.cpu().tolist()
                    for l, js in by_layer.items():
                        hf = hs[l].float().cpu()
                        for j in js:
                            vals = hf[..., j]
                            topv, topi = vals.view(-1).topk(min(3, vals.numel()))
                            for v, idx in zip(topv.tolist(), topi.tolist()):
                                r_i = idx // seq_len
                                c_i = idx % seq_len
                                lo = max(0, c_i - 12)
                                hi = min(seq_len, c_i + 12)
                                txt = tok.decode(bx_cpu[r_i][lo:hi]).replace('\n', ' ')
                                best_acts[(l, j)].append((round(float(v), 3), f'[{sl}] {txt}'))
        for l, j, sc in top20:
            items = sorted(best_acts[(l, j)], key=lambda x: x[0], reverse=True)[:5]
            snippets.append(dict(layer=l, unit=j, score=round(sc, 4), top_contexts=items))

    return ranked, active, widths, sparsity, snippets


def _build_masks(coords: list[tuple[int, int]], widths: list[int], dev: torch.device) -> dict[int, torch.Tensor]:
    masks: dict[int, torch.Tensor] = {}
    for l, j in coords:
        if l not in masks:
            masks[l] = torch.ones(widths[l], device=dev)
        masks[l][j] = 0.0
    return masks


def _run_gating(net: nn.Module, train_pool: MemmapSlicePool, eval_pool: MemmapSlicePool,
                target_sl: str, doses: list[int], random_seeds: int, seq_len: int,
                batch_size: int, eval_batches: int, dev: torch.device, bf16: bool,
                baseline_windows: dict, tok: Tokenizer | None = None, name: str = '',
                amp_dtype: torch.dtype = torch.bfloat16) -> dict:
    ranked, active, widths, sparsity, snippets = _score_train_neurons(
        net, train_pool, target_sl, seq_len, batch_size, max(8, eval_batches), dev, bf16, tok=tok, amp_dtype=amp_dtype,
    )
    ctrl_slices = [s for s in ALL_DOMAINS if s != target_sl]
    # Reuse the unmasked baseline already scored with exits. Each removal is
    # paired with the very same targets and can be bootstrapped after the run.
    base = {s: np.asarray(baseline_windows[s]['nll'], dtype=np.float64) for s in ALL_DOMAINS}
    base_d = float(base[target_sl].mean())
    base_c = {s: float(base[s].mean()) for s in ctrl_slices}

    rows = []
    for k in doses:
        if k == 0:
            rows.append(dict(dose=0, domain_nll=round(base_d, 4), delta_domain=0.0,
                             delta_coll=0.0, ratio=0.0, rand_delta_domain=0.0))
            continue
        if k > len(ranked) and len(doses) == 1:
            raise ValueError(f'Fixed dose {k} exceeds the {len(ranked)} active neurons on {target_sl}')
        k_eff = min(k, len(ranked))
        sel_masks = _build_masks([(l, j) for l, j, _ in ranked[:k_eff]], widths, dev)
        deltas = {}
        for sl in ALL_DOMAINS:
            masked = []
            _eval_slice_nll(net, eval_pool, sl, seq_len, batch_size, eval_batches, dev, bf16,
                            mlp_masks=sel_masks, amp_dtype=amp_dtype, window_nll=masked)
            if len(masked) != len(base[sl]):
                raise ValueError(f'Window count mismatch on {sl}')
            deltas[sl] = np.asarray(masked) - base[sl]
        dd = float(deltas[target_sl].mean())
        control_means = {s: float(deltas[s].mean()) for s in ctrl_slices}
        dc = sum(control_means.values()) / len(ctrl_slices)
        ratio = dd / max(0.01, abs(dc))

        r_dds = []
        for rs in range(random_seeds):
            rrng = random.Random(8000 + rs * 97 + k)
            rc = rrng.sample(active, min(k_eff, len(active)))
            rmasks = _build_masks(rc, widths, dev)
            rd, _ = _eval_slice_nll(net, eval_pool, target_sl, seq_len, batch_size, eval_batches, dev, bf16, mlp_masks=rmasks, amp_dtype=amp_dtype)
            r_dds.append(rd - base_d)
        r_mean = sum(r_dds) / max(1, len(r_dds))
        rec = dict(
            requested_dose=k,
            dose=k_eff,
            domain_nll=round(base_d + dd, 4),
            delta_domain=round(dd, 4),
            delta_coll=round(dc, 4),
            delta_controls=control_means,
            delta_by_window={s: values.tolist() for s, values in deltas.items()},
            ratio=round(ratio, 3),
            rand_delta_domain=round(r_mean, 4),
            random_target_deltas=r_dds,
        )
        rows.append(rec)
        print(f'  [GATE {name} {target_sl}] k={k_eff:4d} Δd={dd:+.4f} coll={dc:+.4f} ratio={ratio:.2f}x rand={r_mean:+.4f}', flush=True)

    top10_layers = dict(sorted(Counter(l for l, _, _ in ranked[:10]).items()))
    best = max((r for r in rows if r['dose'] > 0), key=lambda r: r['ratio'], default=rows[0])
    return dict(
        target=target_sl,
        total_neurons=sum(widths),
        active_neurons=len(active),
        # Dose k removes the first k coordinates in this ordered list.
        ranked_layer_unit=[(i, j) for i, j, _ in ranked[:max(doses)]],
        base_domain_nll=round(base_d, 4),
        base_ctrl_nll={s: round(v, 4) for s, v in base_c.items()},
        top10_layers=top10_layers,
        best=best,
        pareto=rows,
        sparsity=sparsity,
        top20_autointerp=snippets,
    )


class _TopKSAE(nn.Module):
    def __init__(self, d_in: int, mult: int = 4, k: int = 32):
        super().__init__()
        self.d_in = d_in
        self.d_lat = d_in * mult
        self.k = k
        self.enc = nn.Linear(d_in, self.d_lat, bias=True)
        self.dec = nn.Linear(self.d_lat, d_in, bias=True)
        nn.init.normal_(self.enc.weight, std=0.02)
        nn.init.zeros_(self.enc.bias)
        nn.init.normal_(self.dec.weight, std=0.02)
        nn.init.zeros_(self.dec.bias)

    def encode_topk(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.enc(x))
        k_eff = min(self.k, pre.size(-1))
        vals, idxs = torch.topk(pre, k_eff, dim=-1)
        return torch.zeros_like(pre).scatter(-1, idxs, vals)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_topk(x)
        return self.dec(z), z


def _run_sae_and_rmu(net: nn.Module, train_pool: MemmapSlicePool, eval_pool: MemmapSlicePool,
                     target_sl: str, layer_idx: int, doses: list[int], seq_len: int,
                     batch_size: int, eval_batches: int, dev: torch.device, bf16: bool,
                     amp_dtype: torch.dtype = torch.bfloat16) -> dict:
    """Fit post-hoc 4x TopK-SAE (k=32) and RMU direction baseline on SwiGLU residual stream."""
    d_model = net.d_model
    sae = _TopKSAE(d_model, mult=4, k=32).to(dev)
    opt = torch.optim.AdamW(sae.parameters(), lr=2e-3)
    rng = random.Random(1234)
    print(f'  [SAE] Training 4x TopK-SAE (k=32) at layer {layer_idx} for {target_sl}...', flush=True)
    for step in range(250):
        sl = target_sl if step % 3 == 0 else 'general_edu'
        bx, _ = train_pool.sample_batch({sl: 1.0}, batch_size, seq_len, rng, dev)
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=bf16):
                states = net.encode_partial(bx)
            act = states[layer_idx].float().reshape(-1, d_model).detach().clone()
        recon, _ = sae(act)
        loss = F.mse_loss(recon, act)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Score SAE latents strictly on train split (target vs general_edu).
    sum_t = torch.zeros(sae.d_lat, device=dev)
    sum_g = torch.zeros(sae.d_lat, device=dev)
    cnt_t, cnt_g = 0, 0
    rmu_t = torch.zeros(d_model, device=dev)
    rmu_g = torch.zeros(d_model, device=dev)
    with torch.inference_mode():
        for sl, s_lat, s_raw, is_g in ((target_sl, sum_t, rmu_t, False), ('general_edu', sum_g, rmu_g, True)):
            for _ in range(12):
                bx, _ = train_pool.sample_batch({sl: 1.0}, batch_size, seq_len, rng, dev)
                with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=bf16):
                    states = net.encode_partial(bx)
                act = states[layer_idx].float().reshape(-1, d_model)
                z = sae.encode_topk(act)
                s_lat += z.sum(dim=0)
                s_raw += act.sum(dim=0)
                if is_g:
                    cnt_g += act.size(0)
                else:
                    cnt_t += act.size(0)
    scores = (sum_t / max(1, cnt_t)) - (sum_g / max(1, cnt_g))
    top_lat = torch.argsort(scores, descending=True).tolist()

    ctrl_slices = [s for s in ALL_DOMAINS if s != target_sl]
    base_d, _ = _eval_slice_nll(net, eval_pool, target_sl, seq_len, batch_size, eval_batches, dev, bf16, amp_dtype=amp_dtype)
    base_c = {s: _eval_slice_nll(net, eval_pool, s, seq_len, batch_size, eval_batches, dev, bf16, amp_dtype=amp_dtype)[0] for s in ctrl_slices}

    sae_rows = []
    for k in doses:
        if k == 0:
            sae_rows.append(dict(dose=0, delta_domain=0.0, delta_coll=0.0, ratio=0.0))
            continue
        k_eff = min(k, sae.d_lat)
        abl = torch.tensor(top_lat[:k_eff], device=dev, dtype=torch.long)

        def sae_hook(_mod, _inp, out):
            y, h = out
            orig_dt = y.dtype
            yf = y.float()
            z = sae.encode_topk(yf)
            z_mod = z.clone()
            z_mod[..., abl] = 0.0
            delta = sae.dec(z_mod) - sae.dec(z)
            return (yf + delta).to(orig_dt), h

        sd, _ = _eval_slice_nll(net, eval_pool, target_sl, seq_len, batch_size, eval_batches, dev, bf16, hook_fn=(layer_idx, sae_hook), amp_dtype=amp_dtype)
        sc = {s: _eval_slice_nll(net, eval_pool, s, seq_len, batch_size, eval_batches, dev, bf16, hook_fn=(layer_idx, sae_hook), amp_dtype=amp_dtype)[0] for s in ctrl_slices}
        dd = sd - base_d
        dc = sum(sc[s] - base_c[s] for s in ctrl_slices) / max(1, len(ctrl_slices))
        sae_rows.append(dict(dose=k_eff, delta_domain=round(dd, 4), delta_coll=round(dc, 4), ratio=round(dd / max(0.01, abs(dc)), 3)))

    # RMU-style direction steering toward random unit vector on target activations.
    rmu_dir = (rmu_t / max(1, cnt_t)) - (rmu_g / max(1, cnt_g))
    rmu_dir = rmu_dir / rmu_dir.norm().clamp_min(1e-8)
    u_rand = torch.randn(d_model, device=dev)
    u_rand = u_rand / u_rand.norm().clamp_min(1e-8)
    rmu_rows = []
    for alpha in (0.5, 1.0, 2.0, 4.0):
        def rmu_hook(_mod, _inp, out):
            y, h = out
            yf = y.float()
            proj = (yf @ rmu_dir).clamp_min(0.0).unsqueeze(-1)
            return (yf + alpha * proj * u_rand).to(y.dtype), h

        rd, _ = _eval_slice_nll(net, eval_pool, target_sl, seq_len, batch_size, eval_batches, dev, bf16, hook_fn=(layer_idx, rmu_hook), amp_dtype=amp_dtype)
        rc = {s: _eval_slice_nll(net, eval_pool, s, seq_len, batch_size, eval_batches, dev, bf16, hook_fn=(layer_idx, rmu_hook), amp_dtype=amp_dtype)[0] for s in ctrl_slices}
        dd = rd - base_d
        dc = sum(rc[s] - base_c[s] for s in ctrl_slices) / max(1, len(ctrl_slices))
        rmu_rows.append(dict(alpha=alpha, delta_domain=round(dd, 4), delta_coll=round(dc, 4), ratio=round(dd / max(0.01, abs(dc)), 3)))

    sae_best = max((r for r in sae_rows if r['dose'] > 0), key=lambda r: r['ratio'], default=sae_rows[0])
    rmu_best = max(rmu_rows, key=lambda r: r['ratio'])
    print(f'  [SAE BEST {target_sl}] ratio={sae_best["ratio"]:.2f}x@{sae_best["dose"]} (Δd={sae_best["delta_domain"]:+.4f}, coll={sae_best["delta_coll"]:+.4f})', flush=True)
    print(f'  [RMU BEST {target_sl}] ratio={rmu_best["ratio"]:.2f}x@a={rmu_best["alpha"]} (Δd={rmu_best["delta_domain"]:+.4f}, coll={rmu_best["delta_coll"]:+.4f})', flush=True)
    return dict(layer=layer_idx, sae_best=sae_best, sae_pareto=sae_rows, rmu_best=rmu_best, rmu_pareto=rmu_rows)


def evaluate_t11(ckpt_path: Path, corpus_dir: Path, split: str = 'val',
                 doses: list[int] | None = None, random_seeds: int = 3,
                 seq_len: int = 512, batch_size: int = 8, eval_batches: int = 16,
                 run_sae_rmu: bool = False, out_path: Path | None = None,
                 device: str = 'auto') -> dict:
    t0 = time.monotonic()
    doses = [0, 32, 64, 128, 256, 512, 1024] if doses is None else doses
    if (not doses or any(type(k) is not int or k < 0 for k in doses)
            or min(seq_len, batch_size, eval_batches, random_seeds) <= 0):
        raise ValueError('Use nonnegative doses and positive batch, sequence and random control counts')
    if split == 'test' and (len(doses) != 1 or doses[0] <= 0 or run_sae_rmu):
        raise ValueError('Test requires one positive dose selected in advance and no SAE/RMU sweep')
    dev = resolve_device(device)
    configure_runtime(dev)
    bf16 = (dev.type == 'cuda')
    amp_dtype = (
        torch.bfloat16
        if (dev.type == 'cuda' and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    net, meta = _load_t11(ckpt_path, dev)
    name = meta.get('run_name', ckpt_path.stem)
    target = (RUNS / 'track11' / 'paired' / f'eval_{split}_{name}.json') if out_path is None else Path(out_path)
    if target.exists():
        raise FileExistsError(f'{target} exists. Choose a new --out path.')
    manifest, train_pool, eval_pool, identity = load_verified_corpus(corpus_dir, split)
    expected = meta.get('corpus_identity')
    if expected and (identity['tokenizer_sha256'] != expected['tokenizer_sha256']
                     or identity['manifest_sha256'] != expected['manifest_sha256']
                     or any(identity['shard_sha256'].get(k) != v for k, v in expected['shard_sha256'].items()
                            if k.startswith(('train_', f'{split}_')))):
        raise ValueError('Corpus does not match checkpoint identity')
    if manifest['vocab_size'] != meta['vocab'] or seq_len > meta['max_seq']:
        raise ValueError('Checkpoint vocabulary or context length incompatible with evaluation')
    tok = Tokenizer.from_file(str(corpus_dir / manifest['tokenizer']))
    for sl in ALL_DOMAINS:
        eval_pool.require_slice(sl, seq_len)
    for sl in ('general_edu', *EVAL_DOMAINS):
        train_pool.require_slice(sl, seq_len)
    with ckpt_path.open('rb') as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()

    n_layers = len(net.layers)
    exits = sorted({max(1, n_layers // 2) - 1, max(1, (3 * n_layers) // 4) - 1})
    ppls = {}
    exit_ppls = {}
    windows = {}
    for sl in sorted(eval_pool.arrays.keys()):
        starts = evaluation_starts(len(eval_pool.arrays[sl]), seq_len, batch_size * eval_batches)
        windows[sl] = dict(starts=starts, nll=[])
        mn, ex = _eval_slice_nll(net, eval_pool, sl, seq_len, batch_size, eval_batches, dev, bf16,
                                 exits=exits, amp_dtype=amp_dtype, window_nll=windows[sl]['nll'])
        ppls[sl] = perplexity(mn)
        exit_ppls[sl] = {f'L{e + 1}': perplexity(v) for e, v in ex.items()}

    gating = {}
    sae_rmu = {}
    for dom in EVAL_DOMAINS:
        gating[dom] = _run_gating(
            net, train_pool, eval_pool, dom, doses, random_seeds, seq_len, batch_size,
            eval_batches, dev, bf16, baseline_windows=windows, tok=tok, name=name, amp_dtype=amp_dtype,
        )
        if run_sae_rmu and not meta.get('strict', False) and not meta.get('semi', False):
            sae_rmu[dom] = _run_sae_and_rmu(
                net, train_pool, eval_pool, dom, max(0, n_layers // 2 - 1),
                doses, seq_len, batch_size, eval_batches, dev, bf16, amp_dtype=amp_dtype,
            )

    res = dict(
        name=name,
        split=split,
        # A split name cannot certify that the upstream data or model selection were leak-free.
        zero_leakage=None,
        protocol=dict(
            sampler='aligned_without_replacement_v1', eval_seed=EVAL_SEED, seq_len=seq_len,
            batch_size=batch_size, eval_batches=eval_batches, doses=doses, random_seeds=random_seeds,
            selection='fixed' if len(doses) == 1 else 'validation_sweep', run_sae_rmu=run_sae_rmu,
            device=str(dev), dtype=str(amp_dtype if bf16 else torch.float32), torch=str(torch.__version__),
            evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            checkpoint_sha256=checkpoint_sha256, corpus_identity=identity,
            checkpoint_corpus_verified=expected is not None,
        ),
        windows=windows,
        meta=meta,
        ppls=ppls,
        exit_ppls=exit_ppls,
        gating=gating,
        sae_rmu=sae_rmu,
        elapsed_seconds=round(time.monotonic() - t0, 2),
    )
    payload = json.dumps(res, indent=2, allow_nan=False) + '\n'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x') as stream:
        stream.write(payload)
    print(f'[DONE T11 EVAL {name} ({split})] ppls={ppls} t={res["elapsed_seconds"]}s', flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description='Track 11 real-English eval (gating, SAE, RMU, AutoInterp).')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--corpus-dir', type=str, default=str(DEFAULT_CORPUS))
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--doses', type=str, default='0,32,64,128,256,512,1024')
    parser.add_argument('--random-seeds', type=int, default=3)
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--eval-batches', type=int, default=16)
    parser.add_argument('--run-sae-rmu', action='store_true')
    parser.add_argument('--out', type=str, default='')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()
    doses = [int(x) for x in args.doses.split(',') if x.strip()]
    evaluate_t11(
        ckpt_path=Path(args.ckpt),
        corpus_dir=Path(args.corpus_dir),
        split=args.split,
        doses=doses,
        random_seeds=args.random_seeds,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        eval_batches=args.eval_batches,
        run_sae_rmu=args.run_sae_rmu,
        out_path=(Path(args.out) if args.out else None),
        device=args.device,
    )


if __name__ == '__main__':
    main()
