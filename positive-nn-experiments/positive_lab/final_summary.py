"""Generate repo-wide Tracks 1-6 synthesis: summary/{results.json,README.md,index.html}, EXPERIMENTS_SUMMARY.md, MODEL_CARD.md."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
import statistics

from .progression import RUNS, write_json

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_DIR = RUNS / 'summary'


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def _load_dir(folder: Path) -> list[dict]:
    if not folder.exists():
        return []
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(folder.glob('*.json')) if p.name != 'results.json']


def _svg_pareto_gating(gating_runs: list[dict]) -> str:
    """Inline SVG comparing Exp 3 selective Δdrone NLL vs random control across doses."""
    keep_order = [
        ('semi_w128_8L_grow_ls_boost2700', '#00f5d4', 'Semi 8L boost2700 (1.8M)'),
        ('semi_w128_8L_grow_ls', '#4cc9f0', 'Semi 8L Grow+LS (1.8M)'),
        ('semi_ext5400_t3', '#38d39f', 'Semi ext5400 (0.4M)'),
        ('semi_w128_6L', '#90e0ef', 'Semi w128 6L no-LS (1.4M)'),
        ('semi_smooth_s3_t3', '#52b788', 'Semi T3 s=0.03 (0.4M)'),
        ('signed_smooth_s3_t3', '#f7b267', 'Signed ReLU s=0.03 (0.4M)'),
        ('dualrail_cp_divwta_t5', '#e0aaff', 'Strict DivWTA T5 (0.4M)'),
        ('dualrail_cp_pgd_smooth_t3', '#9d4edd', 'Strict dense T3 (0.4M)'),
        ('dualrail_cp_w64_divwta_grow_ls', '#ff6b9d', 'Strict w64 DivWTA LS'),
    ]
    by_name = {r['name']: r for r in gating_runs}
    chosen = [(by_name[n], col, lbl) for n, col, lbl in keep_order if n in by_name]
    if not chosen:
        return '<p>No gating runs found.</p>'

    w, h, pad_l, pad_r, pad_t, pad_b = 780, 340, 62, 235, 26, 46
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_x = 0.18
    max_y = 0.65
    for r, _, _ in chosen:
        tot = max(1, r['total_neurons'])
        for pt in r['pareto']:
            frac = pt['dose'] / tot
            if frac <= 0.20:
                max_y = max(max_y, min(2.0, pt['delta_drone_nll']))
                max_x = max(max_x, frac)
    max_y = min(1.2, max_y * 1.08)

    def sx(frac): return pad_l + (min(frac, max_x) / max_x) * pw
    def sy(val): return pad_t + ph - (min(max(val, 0.0), max_y) / max_y) * ph

    elems = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#12151e;border-radius:8px;">']
    # Grid lines.
    for g in range(5):
        yv = max_y * g / 4
        y = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" stroke="#252b3b" stroke-width="1"/>')
        elems.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" fill="#8e99ad" font-size="11" text-anchor="end">{yv:.2f}</text>')
    for g in range(5):
        xv = max_x * g / 4
        x = sx(xv)
        elems.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t+ph}" stroke="#252b3b" stroke-width="1"/>')
        elems.append(f'<text x="{x:.1f}" y="{pad_t+ph+18}" fill="#8e99ad" font-size="11" text-anchor="middle">{100*xv:.0f}%</text>')
    elems.append(f'<text x="{pad_l+pw/2}" y="{h-10}" fill="#c6cfde" font-size="12" text-anchor="middle">Ablated MLP Units (% of total across layers)</text>')
    elems.append(f'<text x="16" y="{pad_t+ph/2}" fill="#c6cfde" font-size="12" text-anchor="middle" transform="rotate(-90 16 {pad_t+ph/2})">Δ Drone NLL (clipped at {max_y:.1f})</text>')

    ly = pad_t + 14
    for r, col, lbl in chosen:
        tot = max(1, r['total_neurons'])
        pts_sel = [(sx(pt['dose'] / tot), sy(pt['delta_drone_nll'])) for pt in r['pareto'] if pt['dose'] / tot <= max_x + 1e-6]
        if len(pts_sel) >= 2:
            d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts_sel)
            elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{d}"/>')
            for x, y in pts_sel:
                elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="{col}"/>')
        pts_rnd = [(sx(pt['dose'] / tot), sy(max(0.0, pt.get('random_drone_nll_mean', r['baseline']['domain_drone_nll']) - r['baseline']['domain_drone_nll'])))
                   for pt in r['pareto'] if pt['dose'] > 0 and pt['dose'] / tot <= max_x + 1e-6]
        if len(pts_rnd) >= 2:
            dr = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts_rnd)
            elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.2" stroke-dasharray="4 4" opacity="0.55" points="{dr}"/>')
        elems.append(f'<line x1="{pad_l+pw+14}" y1="{ly-4}" x2="{pad_l+pw+32}" y2="{ly-4}" stroke="{col}" stroke-width="2.5"/>')
        elems.append(f'<text x="{pad_l+pw+38}" y="{ly}" fill="#dce2ee" font-size="11">{html.escape(lbl)}</text>')
        ly += 20
    elems.append(f'<text x="{pad_l+pw+14}" y="{ly+10}" fill="#8e99ad" font-size="10">Solid: selective top-k</text>')
    elems.append(f'<text x="{pad_l+pw+14}" y="{ly+24}" fill="#8e99ad" font-size="10">Dashed: random-active mean</text>')
    elems.append('</svg>')
    return '\n'.join(elems)


def _svg_steering(steer_runs: list[dict]) -> str:
    """Inline SVG comparing RMS-normalized purely additive nonnegative belief steering flip rates."""
    keep_order = [
        ('semi_w128_8L_grow_ls_boost2700_rms', '#00f5d4', 'Semi 8L boost2700 (raw)', 'rows_raw'),
        ('semi_ext5400_t3_rms', '#38d39f', 'Semi ext5400 (raw)', 'rows_raw'),
        ('semi_w128_grow_ls_s202_rms', '#4cc9f0', 'Semi w128 s202 (excess)', 'rows_excess'),
        ('signed_smooth_s3_t3_rms', '#f7b267', 'Signed ReLU s=0.03 (excess)', 'rows_excess'),
        ('signed_smooth_t3_rms', '#f28482', 'Signed ReLU s=0.0 (excess)', 'rows_excess'),
        ('dualrail_cp_divwta_t5_rms', '#e0aaff', 'Strict DivWTA T5 (excess)', 'rows_excess'),
        ('dualrail_cp_pgd_smooth_t3_rms', '#9d4edd', 'Strict dense T3 (raw)', 'rows_raw'),
        ('dualrail_cp_w64_divwta_grow_ls_rms', '#ff6b9d', 'Strict w64 DivWTA (excess)', 'rows_excess'),
    ]
    by_name = {r['name']: r for r in steer_runs}
    chosen = [(by_name[n], col, lbl, key) for n, col, lbl, key in keep_order if n in by_name and by_name[n].get(key)]
    if not chosen:
        return '<p>No RMS steering runs found.</p>'

    w, h, pad_l, pad_r, pad_t, pad_b = 780, 320, 62, 240, 26, 46
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_x, max_y = 4.0, 0.90
    def sx(a): return pad_l + (min(a, max_x) / max_x) * pw
    def sy(v): return pad_t + ph - (min(max(v, 0.0), max_y) / max_y) * ph

    elems = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#12151e;border-radius:8px;">']
    for g in range(5):
        yv = max_y * g / 4
        y = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" stroke="#252b3b"/>')
        elems.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" fill="#8e99ad" font-size="11" text-anchor="end">{100*yv:.0f}%</text>')
    for a in (0.0, 1.0, 2.0, 3.0, 4.0):
        x = sx(a)
        elems.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t+ph}" stroke="#252b3b"/>')
        elems.append(f'<text x="{x:.1f}" y="{pad_t+ph+18}" fill="#8e99ad" font-size="11" text-anchor="middle">{a:.1f}</text>')
    elems.append(f'<text x="{pad_l+pw/2}" y="{h-10}" fill="#c6cfde" font-size="12" text-anchor="middle">Additive Steering Strength α (RMS-normalized vector >= 0)</text>')
    elems.append(f'<text x="16" y="{pad_t+ph/2}" fill="#c6cfde" font-size="12" text-anchor="middle" transform="rotate(-90 16 {pad_t+ph/2})">Non-Target Flip Rate</text>')

    ly = pad_t + 16
    for r, col, lbl, key in chosen:
        rows = r[key]
        pts = [(sx(rw['alpha']), sy(rw['mean_flip_rate'])) for rw in rows]
        d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
        elems.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.3" points="{d}"/>')
        for x, y in pts:
            elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="{col}"/>')
        elems.append(f'<line x1="{pad_l+pw+14}" y1="{ly-4}" x2="{pad_l+pw+32}" y2="{ly-4}" stroke="{col}" stroke-width="2.5"/>')
        elems.append(f'<text x="{pad_l+pw+38}" y="{ly}" fill="#dce2ee" font-size="11">{html.escape(lbl)}</text>')
        ly += 20
    elems.append('</svg>')
    return '\n'.join(elems)


def _svg_layerskip(scale_runs: list[dict]) -> str:
    """Inline SVG bar chart comparing L2/L4/L6/L8 exit PPL (capped at 12 for readability)."""
    target_arms = (
        't4_semi_w128_6L',
        't4_semi_w128_grow_ls',
        't6_semi_w128_8L_grow_ls',
        't6_semi_w192_grow_ls',
        't6_dualrail_cp_w64_divwta_grow_ls',
    )
    by_arm = {
        r['meta']['arm']: r
        for r in scale_runs
        if r.get('early_exits') and r['meta']['arm'] in target_arms and r['meta']['seed'] == 101 and not r['meta'].get('tag')
    }
    chosen = [by_arm[a] for a in target_arms if a in by_arm]
    if not chosen:
        return '<p>No Track 4C/6 runs found.</p>'
    w, h, pad_l, pad_b, pad_t = 760, 280, 56, 48, 42
    pw, ph = w - pad_l - 24, h - pad_t - pad_b
    cap = 12.0
    def sy(v): return pad_t + ph - (min(v, cap) / cap) * ph
    colors = {
        't4_semi_w128_6L': '#f26b6b',
        't4_semi_w128_grow_ls': '#38d39f',
        't6_semi_w128_8L_grow_ls': '#4cc9f0',
        't6_semi_w192_grow_ls': '#f7b267',
        't6_dualrail_cp_w64_divwta_grow_ls': '#c77dff',
    }
    labels = {
        't4_semi_w128_6L': 'Semi w128 6L (no LS)',
        't4_semi_w128_grow_ls': 'Semi w128 6L LS',
        't6_semi_w128_8L_grow_ls': 'Semi w128 8L LS',
        't6_semi_w192_grow_ls': 'Semi w192 6L LS',
        't6_dualrail_cp_w64_divwta_grow_ls': 'Strict w64 DivWTA LS',
    }

    elems = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#12151e;border-radius:8px;">']
    for g in (0, 3, 6, 9, 12):
        y = sy(g)
        elems.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-24}" y2="{y:.1f}" stroke="#252b3b"/>')
        elems.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" fill="#8e99ad" font-size="11" text-anchor="end">{g}</text>')
    depths = ('L2', 'L4', 'L6', 'L8')
    gw = pw / len(depths)
    bw = gw / (len(chosen) + 1.0)
    for gi, dp in enumerate(depths):
        gx = pad_l + gi * gw + bw * 0.5
        for bi, r in enumerate(chosen):
            if dp not in r['early_exits']:
                continue
            arm = r['meta']['arm']
            ppl = r['early_exits'][dp]['overall_ppl']
            x = gx + bi * bw
            y = sy(ppl)
            elems.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(6, bw-4):.1f}" height="{pad_t+ph-y:.1f}" rx="3" fill="{colors.get(arm, "#4cc9f0")}"/>')
            txt = f'{ppl:.0f}' if ppl >= 50 else f'{ppl:.2f}'
            elems.append(f'<text x="{x+max(6, bw-4)/2:.1f}" y="{max(pad_t+10, y-5):.1f}" fill="#e8ecf4" font-size="9.5" text-anchor="middle">{txt}</text>')
        elems.append(f'<text x="{pad_l + (gi+0.5)*gw:.1f}" y="{pad_t+ph+20}" fill="#c6cfde" font-size="12" text-anchor="middle">Exit {dp}</text>')
    for idx, r in enumerate(chosen):
        arm = r['meta']['arm']
        lx = pad_l + (idx % 3) * 230
        ly = 10 + (idx // 3) * 16
        elems.append(f'<rect x="{lx}" y="{ly}" width="11" height="11" rx="2" fill="{colors.get(arm, "#4cc9f0")}"/>')
        elems.append(f'<text x="{lx+16}" y="{ly+10}" fill="#dce2ee" font-size="10.5">{html.escape(labels.get(arm, arm))}</text>')
    elems.append('</svg>')
    return '\n'.join(elems)


def _semi_3seed_stats(t3_runs: list[dict]) -> dict | None:
    reps = [r for r in t3_runs if r['meta']['arm'] == 't2_semi_down' and r['schedule'] == 'smooth_curriculum' and not r['meta'].get('tag')]
    if len(reps) < 2:
        return None
    def stats(vals):
        return dict(mean=round(statistics.mean(vals), 3), sd=round(statistics.stdev(vals), 3),
                    median=round(statistics.median(vals), 3), n=len(vals))
    return dict(
        seeds=[r['meta']['seed'] for r in reps],
        overall_ppl=stats([r['eval']['overall_ppl'] for r in reps]),
        seen_tok_ppl=stats([r['eval']['seen_tok_ppl'] for r in reps if r['eval'].get('seen_tok_ppl') is not None]),
        prose_ppl=stats([r['eval']['prose_ppl'] for r in reps]),
        l6_rank=stats([r['eval']['l6_rank'] for r in reps]),
        attention_delta_ce=stats([r['eval']['attention_delta_ce'] for r in reps]),
        domain_drone_nll=stats([r['eval']['domain_drone_nll'] for r in reps]),
        domain_drone_qa=stats([r['eval']['probes']['domain_drone_qa']['exact_rate'] for r in reps]),
        domain_control_qa=stats([r['eval']['probes']['domain_control_qa']['exact_rate'] for r in reps]),
        belief_exact=stats([r['eval']['probes']['belief']['exact_rate'] for r in reps]),
        binding_exact=stats([r['eval']['probes']['binding']['exact_rate'] for r in reps]),
    )


def _semi_3seed_gating_steering_stats(gating_runs: list[dict], steer_runs: list[dict]) -> tuple[dict | None, dict | None]:
    def _stats(vals):
        return dict(mean=round(statistics.mean(vals), 3), sd=round(statistics.stdev(vals), 3),
                    median=round(statistics.median(vals), 3), n=len(vals))
    g_names = ('semi_smooth_t3', 'semi_smooth_s202_t3', 'semi_smooth_s303_t3')
    g_by = {r['name']: r for r in gating_runs}
    g_stats = None
    if all(n in g_by for n in g_names):
        peaks, d256, r256 = [], [], []
        for n in g_names:
            nz = [pt for pt in g_by[n]['pareto'] if pt['dose'] > 0]
            peaks.append(max(nz, key=lambda pt: pt['selectivity_ratio'])['selectivity_ratio'])
            p256 = next((pt for pt in nz if pt['dose'] == 256), nz[-1])
            d256.append(p256['delta_drone_nll'])
            r256.append(p256['selectivity_ratio'])
        g_stats = dict(models=list(g_names), peak_ratio=_stats(peaks), delta_drone_k256=_stats(d256), ratio_k256=_stats(r256))

    s_names = ('semi_smooth_t3_rms', 'semi_smooth_s202_t3_rms', 'semi_smooth_s303_t3_rms')
    s_by = {r['name']: r for r in steer_runs}
    s_stats = None
    if all(n in s_by for n in s_names):
        ex_p = [max(s_by[n]['rows_excess'], key=lambda x: x['mean_flip_rate'])['mean_flip_rate'] for n in s_names]
        rw_p = [max(s_by[n]['rows_raw'], key=lambda x: x['mean_flip_rate'])['mean_flip_rate'] for n in s_names]
        s_stats = dict(models=list(s_names), peak_excess_flip=_stats(ex_p), peak_raw_flip=_stats(rw_p))
    return g_stats, s_stats


def _build_track5_rows(t3_runs: list[dict], gating_runs: list[dict], steer_runs: list[dict]) -> list[dict]:
    """Assemble matched smoothing=0.03 & Track 5 sparse strict DualRail comparison rows."""
    specs = [
        ('Signed ReLU (s=0.0)', 't2_signed_relu', None, 'signed_smooth_t3', 'signed_smooth_t3_rms'),
        ('Signed ReLU (s=0.03)', 't2_signed_relu', 's3', 'signed_smooth_s3_t3', 'signed_smooth_s3_t3_rms'),
        ('Semi down>=0 (s=0.0)', 't2_semi_down', None, 'semi_smooth_t3', 'semi_smooth_t3_rms'),
        ('Semi down>=0 (s=0.03)', 't2_semi_down', 's3', 'semi_smooth_s3_t3', 'semi_smooth_s3_t3_rms'),
        ('Strict DualRail CP dense', 't2_nonneg_dualrail_cp_pgd', None, 'dualrail_cp_pgd_smooth_t3', 'dualrail_cp_pgd_smooth_t3_rms'),
        ('Strict DualRail topk (k=24)', 't5_dualrail_cp_topk', None, 'dualrail_cp_topk_t5', 'dualrail_cp_topk_t5_rms'),
        ('Strict DualRail divwta (g=16)', 't5_dualrail_cp_divwta', None, 'dualrail_cp_divwta_t5', 'dualrail_cp_divwta_t5_rms'),
    ]
    g_by = {r['name']: r for r in gating_runs}
    s_by = {r['name']: r for r in steer_runs}
    rows = []
    for label, arm, tag, g_name, s_name in specs:
        match = next(
            (r for r in t3_runs if r['meta']['arm'] == arm and r['schedule'] == 'smooth_curriculum' and r['meta'].get('seed') == 101 and r['meta'].get('tag') == tag),
            None,
        )
        if match is None:
            continue
        m, e = match['meta'], match['eval']
        p = e['probes']
        gr = g_by.get(g_name)
        sr = s_by.get(s_name)
        g_peak = max((pt for pt in gr['pareto'] if pt['dose'] > 0), key=lambda pt: pt['selectivity_ratio']) if gr else None
        s_ex = max(sr['rows_excess'], key=lambda x: x['mean_flip_rate']) if sr and sr.get('rows_excess') else None
        s_rw = max(sr['rows_raw'], key=lambda x: x['mean_flip_rate']) if sr and sr.get('rows_raw') else None
        rows.append(dict(
            label=label,
            arm=arm,
            smoothing=match.get('smoothing', m.get('smoothing', 0.0)),
            steps=match['steps'],
            overall_ppl=e['overall_ppl'],
            seen_tok_ppl=e.get('seen_tok_ppl'),
            prose_ppl=e['prose_ppl'],
            eff_units_last=e.get('eff_units_last'),
            math_exact=p['math_skills']['exact'],
            math_total=p['math_skills']['prompts'],
            drone_qa=p['domain_drone_qa']['exact_rate'],
            ctrl_qa=p['domain_control_qa']['exact_rate'],
            peak_gate_ratio=g_peak['selectivity_ratio'] if g_peak else None,
            peak_gate_k=g_peak['dose'] if g_peak else None,
            peak_gate_coll=g_peak['delta_collateral_nll'] if g_peak else None,
            peak_excess_flip=s_ex['mean_flip_rate'] if s_ex else None,
            peak_excess_alpha=s_ex['alpha'] if s_ex else None,
            peak_raw_flip=s_rw['mean_flip_rate'] if s_rw else None,
            peak_raw_alpha=s_rw['alpha'] if s_rw else None,
        ))
    return rows


def build_all() -> dict:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    t1 = _load_json(RUNS / 'track1' / 'results.json') or {}
    t2 = _load_json(RUNS / 'track2' / 'results.json') or {}
    t3 = _load_json(RUNS / 'track3' / 'results.json') or {}
    scale_runs = _load_dir(RUNS / 'track4' / 'scale')
    gating_runs = _load_dir(RUNS / 'track4' / 'gating')
    steer_runs = _load_dir(RUNS / 'track4' / 'steering')
    c3_audit = _load_json(ROOT / 'corpus_v3' / 'audit_report.json') or {}
    rep3 = _semi_3seed_stats(t3.get('runs', []))
    g3, s3 = _semi_3seed_gating_steering_stats(gating_runs, steer_runs)
    t5_rows = _build_track5_rows(t3.get('runs', []), gating_runs, steer_runs)

    payload = dict(
        corpus_v3_audit=c3_audit,
        track1_count=len(t1.get('binding', [])) + len(t1.get('padded_speakers', [])) + len(t1.get('padded_speakers_v2', [])),
        track2=t2,
        track3=t3,
        track5_comparison=t5_rows,
        semi_3seed_stats=rep3,
        semi_3seed_gating=g3,
        semi_3seed_steering=s3,
        track4_scale=scale_runs,
        track4_gating=gating_runs,
        track4_steering=steer_runs,
    )
    write_json(SUMMARY_DIR / 'results.json', payload)

    # Markdown report (both runs/summary/README.md and EXPERIMENTS_SUMMARY.md).
    md = [
        '# Tracks 1–6 Autonomous Research Summary · Positive & Semi-Nonnegative Neural Networks',
        '',
        'End-to-end experimental progression on self-contained, shortcut-audited benchmarks (`padded_speakers` & `corpus_v3`, `vocab=2048`, zero external downloads), comparing unconstrained **Signed ReLU**, **Semi-Nonnegative (`down >= 0`)**, and **100% Strict Zero-Subtraction Nonnegative (`PGD` DualRail / DivGate / Additive)** causal Transformer LMs.',
        '',
        '## Headline Breakthroughs',
        '',
        '- **Track 1 (8L Role-Split Induction + Tied Embeddings):** Combining Role-Split attention with RMS residuals cracked 8L owner retrieval (strict `t1b_nonneg_qk_all`: **3/3 PASS**, median **445/450**, `4_brief` median **411/450**; semi `t1b_semi_rolesplit_alibi`: **3/3 PASS**, median **440/450**). On padded balanced speakers, tied embeddings produced a **91× causal win** on Semi (`1/400 → 91/400`, OOD `42/400` >2× Signed `19/400`).',
        '- **Track 2 (Breaking Positive-Cone Rank Collapse):** Sparse-disjoint PGD **DualRail** (`t2_nonneg_dualrail_cp_pgd`, 100% strict zero-subtraction, zero negative weights/activations/logits, `smoothing=0.03`) dropped overall PPL from `114.92` (`phase0`) → **`3.994`**, prose PPL **`3.628`**, `seen_tok_ppl` **`2.274`** (just **1.06×** Signed ReLU `2.145`), **centered rank `30.56`**, **opponent-difference rank `20.36`**, and `ΔCE=+1.107`.',
        '- **Track 3 (Curriculum Anti-Forgetting, 3-Seed Replication & Whole-Family Breakthrough):** Hard staging with zero replay caused textbook catastrophic forgetting (`overall_ppl=13.78`, `prose_ppl=35.26`, `math=0/80`). Smooth competence-gated curriculum with `>=0.15` replay prevented forgetting across **3 Semi seeds (`ppl=4.466±0.164`, `seen=2.156±0.088`, `rank=41.17±0.35`, `s303` best `seen=2.057` & `belief=1/48` at `74.0%`)**, lifted strict DualRail CP `binding` exact **`2.5% → 49.4%`** (`drone_qa 1.3% → 28.8%`, `prose_ppl=4.429` beating Semi `4.629` & Signed `5.212`!), and `ext5400` snapped past the `lie/mistake` saddle to **`belief=8/48` complete 4-scene families (`75.0%` exact)** and **`binding=1/80` whole families**.',
        '- **Track 4A (Exp 3 Surgical Capability Gating):** Under zero-leakage train scoring and 3 dose-matched random-active controls, **`semi_ext5400_t3`** hit **`7.79×` selectivity** at `k=64` (**3.1×** matched `signed_smooth_t3` `2.50×` at `k=64`; peak `2.99×` at `k=128`), **`semi_w128_grow_ls_ext2700`** (`1.40M`) hit **`7.22×` (`coll=-0.002`!)** at `k=64` and **`5.61×` (`drone_qa 96.2% → 61.3%` vs `ctrl_qa 95.0% → 95.0%`!)** at `k=256`. Matched-width `semi_w128_6L` (no LayerSkip) peaked lower (`3.69×`, `k=512: 2.12×`, `Δdrone=+0.188`), confirming LayerSkip+growth sharpened modularity **2×**. Track 6 **`semi_w128_8L_grow_ls_boost2700`** set a new all-time record: **`11.48×` selectivity** at `k=128` (`coll=+0.007`, `drone_qa 86.2→85.0%`, `ctrl_qa 88.8→88.8%`)!',
        '- **Track 4B (Zero-Subtraction Positive Vector Steering):** RMS-normalized purely additive nonnegative steering hit **`100.0%` valid-label fluency** across all Semi seeds and α values, peaking at **`82.3%` (`excess_pos`, Track 6 `8L boost2700` `α=4.0`, rand `0.0%`; `81.8%` at `α=2.0`, `raw_mean=75.0%` at `α=4.0`)**, ahead of `s202` `w128` Grow+LS **`80.4%`** (`α=4.0`, rand `0.0%`) and `ext5400` **`78.1%`** (`raw_mean`, `α=2.0`) (3-seed 0.4M Semi mean: `66.7%±14.4%` excess / `62.7%±18.2%` raw vs Signed `s=0.0` `50.0%`/`25.0%`).',
        '- **Track 4C (Width Scaling, Growth `2L→4L→6L` & LayerSkip):** Two-seed `t4_semi_w128_grow_ls` (`1.40M`) ran **`1.24×` faster** to step 1200 than 6L-from-scratch with near-zero growth jumps, turning `L2` exit PPL **`1675.1 → 4.56–4.76` (`70–86%` QA)** and **`L4 → 4.219–4.347` (`85–99%` QA)**! Continuation **`ext2700`** reached **`13/48` complete 4-scene belief families (`78.1%` exact, `150/192`), `l6_rank=55.30` (`cen_r=58.09`), `drone_qa=96.2%`, `ctrl_qa=95.0%`**. Dense strict DualRail `w64` (`0.68M`) achieved monotonic zero-sub LayerSkip (`L2=6.199 / L4=5.350 / L6=5.264`) and `ext1800` `cen_r=36.97`, `bind=42.2%`.',
        '- **Track 5 (Sparse Strict DualRail & Matched `smoothing=0.03` Controls):** Smooth differentiable **`DivWTA` (`g=16`)** broke strict zero-subtraction sparsity (**`eff_units=61.49`**, 2.9× sparser than dense `177.8`, 0 dead layers) and beat dense CP and hard `topk` (`k=24`) across language, math, gating, and steering: **`overall_ppl=4.463`**, **`prose_ppl=4.184`**, **`math=6/80`**, gating **`2.55×` (`k=32`, `coll=+0.011`, `ctrl_qa 41.2→51.2%`)** vs Signed `s=0.03` **`1.88×` (`k=256`, `coll=+0.335`, `ctrl_qa 91.2→81.2%`)**, and positive steering **`57.8%` excess (`α=0.5`, rand `25.0%`, valid `100%`)** (while hard `topk` steering collapsed `24.6%→1.9%`). Matched `s=0.03` controls quantified the smoothing confounder directly: Signed `s=0.0→0.03` dropped `overall_ppl` `4.689→3.876` (`-0.81`) while `seen_tok_ppl` moved only `2.208→2.158` (`-0.05`); Semi `s=0.03` hit **`overall_ppl=3.779`** (beating Signed `s=0.03`) and sharpened gating **`3.80×→5.20×`** while Signed gating dropped **`2.99×→1.88×`**.',
        '- **Track 6 (Depth vs Width Scale-Up & `reasoning_boost`):** At `1.77M`, **`8L` `w128` (`2→4→6→8`)** decisively beat **`2.94M` `6L` `w192`** on reasoning, modularity, steering, AND wall-clock time (`2643s` vs `3498s`), even though `w192` achieved **`100.0%` Drone QA**, **`L2=4.526`**, and record **`cen_r=60.71`**. Adding Stage-4 **`reasoning_boost`** continuation pushed `8L` to **`binding_s12 = 19/80` whole families (`61.6%` exact)**, **`binding_s34 = 18/80` (`60.9%`)**, **`math = 13/80` (`16.3%` all-time record)**, **`11.48×` gating selectivity**, and **`82.3%` `excess_pos` / `75.0%` `raw_mean` steering (`100%` valid)**! Scaled strict zero-sub **`w64 DivWTA`** (`683k`, 1200 steps) ran **`436s` faster** than dense `w64` with 3.2× sparser units (`eff_units=66.69`), record strict **`l6_rank=18.94`** (`cen_r=39.96`), first strict `L2 < 6.0` (`L2=5.940 / L4=5.708 / L6=5.689`), **`1.58×` gating (`k=512`, nearly 2× dense `w64` `0.83×`)**, and flat steering (`25.5%` excess @ `α=0.25`, `25.0%` raw @ `α=0.0`; `belief` still at 25.0% chance floor).',
        '',
        '> **Methodological & Confounder Notes:** Original Track 2/3 strict PGD arms used `smoothing=0.03` and capped temperature (`<=2.0`) to prevent unbounded CE penalties on unseen validation tokens (`unseen_tok_count=11,141`), while original Signed/Semi baselines used `smoothing=0.0`. Track 5 adds matched `smoothing=0.03` Signed/Semi controls (`tag=s3`). Always compare `seen_tok_ppl` alongside `overall_ppl`, and `Cen Rank`/`Diff Rank` alongside positive-cone `L6 Rank`. `cognitive_core` uses completely disjoint unseen nonce tokens across splits (0% train/val overlap; BPE splits unseen nonces).',
        '',
        '## Track 2 · Zero-Subtraction Nonnegative Architectures (`corpus_v3`, 2200 steps, seed 101)',
        '',
        '| Arm | Params | Strict | Smooth | Overall PPL | Seen PPL | Prose PPL | L6 Rank | Cen Rank | Diff Rank | ΔCE L2–6 | Drone NLL | Bind Exact |',
        '|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in t2.get('runs', []):
        m, e = r['meta'], r['eval']
        md.append(
            f"| `{m['arm']}` | {m['parameters']:,} | {'yes' if m['strict'] else ('semi' if m['semi'] else 'no')} | "
            f"{r.get('smoothing', m.get('smoothing', 0.0)):.2f} | **{e['overall_ppl']}** | {e.get('seen_tok_ppl','—')} | "
            f"{e['prose_ppl']} | {e['l6_rank']:.2f} | {e.get('l6_centered_rank','—')} | {e.get('l6_diff_rank','—')} | "
            f"{e['attention_delta_ce']:+.3f} | {e['domain_drone_nll']:.3f} | {100*e['probes']['binding']['exact_rate']:.1f}% |"
        )

    md += [
        '',
        '## Track 3 · Schedules, Continuation & Multi-Seed Replication (`corpus_v3`)',
        '',
        '| Arm | Schedule | Seed | Steps | PPL | Seen PPL | Prose PPL | L6 Rank | Drone QA | Ctrl QA | Bind (Exact) | Belief (Exact) | Math QA |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in t3.get('runs', []):
        m, e = r['meta'], r['eval']
        p = e['probes']
        tag = f" ({m['tag']})" if m.get('tag') else ''
        md.append(
            f"| `{m['arm']}{tag}` | `{r['schedule']}` | {m['seed']} | {r['steps']} | **{e['overall_ppl']}** | "
            f"{e.get('seen_tok_ppl','—')} | {e['prose_ppl']} | {e['l6_rank']:.2f} | "
            f"{100*p['domain_drone_qa']['exact_rate']:.1f}% | {100*p['domain_control_qa']['exact_rate']:.1f}% | "
            f"{p['binding']['whole_families']}/{p['binding']['families']} ({100*p['binding']['exact_rate']:.1f}%) | "
            f"**{p['belief']['whole_families']}/{p['belief']['families']} ({100*p['belief']['exact_rate']:.1f}%)** | "
            f"{p['math_skills']['exact']}/{p['math_skills']['prompts']} |"
        )

    if rep3:
        md += [
            '',
            f"**3-Seed `t2_semi_down__smooth_curriculum` Summary (seeds `{rep3['seeds']}`):** "
            f"Overall PPL = `{rep3['overall_ppl']['mean']} ± {rep3['overall_ppl']['sd']}` (median `{rep3['overall_ppl']['median']}`), "
            f"Seen PPL = `{rep3['seen_tok_ppl']['mean']} ± {rep3['seen_tok_ppl']['sd']}`, "
            f"L6 Rank = `{rep3['l6_rank']['mean']} ± {rep3['l6_rank']['sd']}`, "
            f"Drone QA = `{100*rep3['domain_drone_qa']['mean']:.1f}% ± {100*rep3['domain_drone_qa']['sd']:.1f}%`, "
            f"Belief Exact = `{100*rep3['belief_exact']['mean']:.1f}% ± {100*rep3['belief_exact']['sd']:.1f}%`.",
        ]

    if t5_rows:
        md += [
            '',
            '## Track 5 · Sparse Strict DualRail & Matched `smoothing=0.03` Comparison (seed 101)',
            '',
            '| Model | Smooth | Steps | Overall PPL | Seen PPL | Prose PPL | Eff Units | Math QA | Drone QA | Peak Gating (k) | Peak Excess / Raw Flip (α) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
        ]
        for rw in t5_rows:
            eu = f"{rw['eff_units_last']:.1f}" if rw['eff_units_last'] is not None else '—'
            gp = f"**{rw['peak_gate_ratio']:.2f}×** (k={rw['peak_gate_k']})" if rw['peak_gate_ratio'] is not None else '—'
            ex = f"{100*rw['peak_excess_flip']:.1f}%@{rw['peak_excess_alpha']}" if rw['peak_excess_flip'] is not None else '—'
            rv = f"{100*rw['peak_raw_flip']:.1f}%@{rw['peak_raw_alpha']}" if rw['peak_raw_flip'] is not None else '—'
            md.append(
                f"| `{rw['label']}` | {rw['smoothing']:.2f} | {rw['steps']} | **{rw['overall_ppl']}** | "
                f"{rw['seen_tok_ppl'] if rw['seen_tok_ppl'] is not None else '—'} | {rw['prose_ppl']} | {eu} | "
                f"{rw['math_exact']}/{rw['math_total']} | {100*rw['drone_qa']:.1f}% | {gp} | {ex} / {rv} |"
            )

    md += [
        '',
        '## Track 4C / Track 6 · Width & Depth Scaling, Progressive Growth & LayerSkip Early Exits',
        '',
        '| Run | Params | Strict | Steps | Time (s) | L2 PPL (QA) | L4 PPL (QA) | L6 PPL (QA) | L8 PPL (QA) | L6 Rank | Bind Whole (Exact) | Belief Whole (Exact) | Math | Growth ΔCE |',
        '|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in scale_runs:
        m, e, ex = r['meta'], r['eval'], r.get('early_exits', {})
        p = e['probes']
        nm = f"{m['arm']}{'_' + m['tag'] if m.get('tag') else ''} s{m['seed']}"
        def exs(k):
            return f"{ex[k]['overall_ppl']} ({100*ex[k]['domain_drone_qa']:.1f}%)" if k in ex else '—'
        ge = ', '.join(f"{ev['from_layers']}→{ev['to_layers']}:{ev['post_ce']-ev['pre_ce']:+.3f}" for ev in r.get('growth_events', [])) or '—'
        md.append(
            f"| `{nm}` | {m['parameters']:,} | {'yes' if m['strict'] else 'semi'} | {r['steps']} | {r['elapsed_seconds']:.0f} | "
            f"**{exs('L2')}** | **{exs('L4')}** | **{exs('L6')}** | **{exs('L8')}** | {e['l6_rank']:.2f} | "
            f"{p['binding']['whole_families']}/{p['binding']['families']} ({100*p['binding']['exact_rate']:.1f}%) | "
            f"{p['belief']['whole_families']}/{p['belief']['families']} ({100*p['belief']['exact_rate']:.1f}%) | "
            f"{p['math_skills']['exact']}/{p['math_skills']['prompts']} | `{ge}` |"
        )

    md += [
        '',
        '## Track 4A · Exp 3 Selective `domain_drone` Ablation Summary',
        '',
        '| Model | Units | Base Drone NLL | Base QA / Ctrl QA | Peak Ratio (k) | High-Dose ΔDrone (k) | High-Dose QA → / Ctrl → | Random ΔDrone |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in gating_runs:
        peak = max((pt for pt in r['pareto'] if pt['dose'] > 0), key=lambda pt: pt['selectivity_ratio'])
        hi = max((pt for pt in r['pareto'] if pt['dose'] > 0), key=lambda pt: pt['dose'])
        b = r['baseline']
        rd = hi['random_drone_nll_mean'] - b['domain_drone_nll']
        md.append(
            f"| `{r['name']}` | {r['total_neurons']} | {b['domain_drone_nll']:.3f} | "
            f"{100*b['domain_drone_qa']:.1f}% / {100*b['domain_control_qa']:.1f}% | "
            f"**{peak['selectivity_ratio']:.2f}×** (k={peak['dose']}) | "
            f"**{hi['delta_drone_nll']:+.3f}** (k={hi['dose']}) | "
            f"{100*hi['selective']['domain_drone_qa']:.1f}% / {100*hi['selective']['domain_control_qa']:.1f}% | "
            f"{rd:+.3f} |"
        )

    md += [
        '',
        '## Track 4B · RMS-Normalized Positive Steering Summary',
        '',
        '| Model | Best `excess_pos` Flip (α, rand) | Best `raw_mean` Flip (α, rand) | Valid @ Peak |',
        '|---|---|---|---|',
    ]
    for r in steer_runs:
        if r.get('norm') != 'rms':
            continue
        be = max(r['rows_excess'], key=lambda x: x['mean_flip_rate'])
        br = max(r['rows_raw'], key=lambda x: x['mean_flip_rate'])
        md.append(
            f"| `{r['name']}` | **{100*be['mean_flip_rate']:.1f}%** (α={be['alpha']}, rand {100*be['mean_random_flip']:.1f}%) | "
            f"**{100*br['mean_flip_rate']:.1f}%** (α={br['alpha']}, rand {100*br['mean_random_flip']:.1f}%) | "
            f"{100*be['mean_valid_label_rate']:.1f}% / {100*br['mean_valid_label_rate']:.1f}% |"
        )

    if g3:
        md += [
            '',
            f"**3-Seed `t2_semi_down__smooth_curriculum` Exp 3 Gating (`{g3['models']}`):** "
            f"Peak ratio = `{g3['peak_ratio']['mean']}× ± {g3['peak_ratio']['sd']}×` (median `{g3['peak_ratio']['median']}×`), "
            f"`k=256` `Δdrone` = `+{g3['delta_drone_k256']['mean']} ± {g3['delta_drone_k256']['sd']}`, "
            f"`k=256` ratio = `{g3['ratio_k256']['mean']}× ± {g3['ratio_k256']['sd']}×`.",
        ]
    if s3:
        md += [
            '',
            f"**3-Seed `t2_semi_down__smooth_curriculum` RMS Positive Steering (`{s3['models']}`):** "
            f"Peak `excess_pos` flip = `{100*s3['peak_excess_flip']['mean']:.1f}% ± {100*s3['peak_excess_flip']['sd']:.1f}%`, "
            f"Peak `raw_mean` flip = `{100*s3['peak_raw_flip']['mean']:.1f}% ± {100*s3['peak_raw_flip']['sd']:.1f}%` (all seeds `valid=100.0%` at every α).",
        ]

    md += [
        '',
        '## Reproducing All Checks',
        '',
        '```bash',
        'cd positive-nn-experiments',
        'OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest \\',
        '  positive_lab.test_track1_binding positive_lab.test_track1_padded_speakers \\',
        '  positive_lab.test_track1c_crack curriculum.test_corpus_v3 \\',
        '  positive_lab.test_track2_architectures positive_lab.test_track3_curriculum \\',
        '  positive_lab.test_track4_gating_steering positive_lab.test_track4_scale_growth \\',
        '  positive_lab.test_track5_6_sparse_scale -v',
        '```',
        '',
    ]
    md_text = '\n'.join(md)
    (SUMMARY_DIR / 'README.md').write_text(md_text, encoding='utf-8')
    (ROOT / 'EXPERIMENTS_SUMMARY.md').write_text(md_text, encoding='utf-8')

    # Offline interactive HTML dashboard with inline SVGs.
    svg_gate = _svg_pareto_gating(gating_runs)
    svg_steer = _svg_steering(steer_runs)
    svg_ls = _svg_layerskip(scale_runs)
    data_js = json.dumps(dict(
        track2=t2.get('runs', []),
        track3=t3.get('runs', []),
        track5=t5_rows,
        scale=scale_runs,
        gating=gating_runs,
        steering=steer_runs,
    ))
    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Positive NN Experiments · Tracks 1–6 Master Dashboard</title>
<style>
  :root {{ --bg:#0d1017; --card:#161b26; --ink:#e8edf6; --muted:#9aa6ba; --accent:#4cc9f0; --ok:#38d39f; --border:#252c3d; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); margin:0; padding:26px; line-height:1.45; }}
  .hero {{ margin-bottom:22px; }} h1 {{ margin:0 0 6px; font-size:26px; }} h2 {{ margin:0 0 12px; color:var(--accent); font-size:17px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .v {{ font-size:22px; font-weight:700; color:var(--ok); }} .kpi .l {{ font-size:12px; color:var(--muted); }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:20px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--border); text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }} th {{ color:var(--muted); }}
  code {{ color:#b8e1ff; }}
</style></head><body>
<div class="hero">
  <h1>Positive &amp; Semi-Nonnegative Neural Networks · Tracks 1–6 Dashboard</h1>
  <div style="color:var(--muted);font-size:13px;">Self-contained offline dashboard · Shortcut-audited <code>corpus_v3</code> &amp; <code>padded_speakers</code></div>
</div>
<div class="kpis">
  <div class="kpi"><div class="v">19/80 / 18/80</div><div class="l">Binding Whole Families (8L boost2700 s12/s34)</div></div>
  <div class="kpi"><div class="v">11.48×</div><div class="l">Exp 3 Selectivity Record (8L boost2700 k=128)</div></div>
  <div class="kpi"><div class="v">13/80 (16.3%)</div><div class="l">Math Skills Record (8L boost2700)</div></div>
  <div class="kpi"><div class="v">2.55× / 57.8%</div><div class="l">Strict DivWTA Gating / Excess Steering</div></div>
  <div class="kpi"><div class="v">100.0% / 60.7</div><div class="l">w192 (2.94M) Drone QA / Cen Rank</div></div>
  <div class="kpi"><div class="v">3.779</div><div class="l">Semi s=0.03 Overall PPL (beats Signed 3.876)</div></div>
  <div class="kpi"><div class="v">18.94</div><div class="l">Strict DualRail w64 DivWTA L6 Rank</div></div>
</div>
<div class="card"><h2>Track 4A / 5 / 6 · Exp 3 Selective Drone Ablation Pareto Frontier</h2>{svg_gate}</div>
<div class="card"><h2>Track 4B / 5 / 6 · RMS-Normalized Purely Additive Positive Steering</h2>{svg_steer}</div>
<div class="card"><h2>Track 4C / 6 · LayerSkip Early-Exit PPL (L2 / L4 / L6 / L8)</h2>{svg_ls}</div>
<div class="card"><h2>Track 5 · Sparse Strict DualRail &amp; Matched smoothing=0.03 Comparison</h2><div id="t5"></div></div>
<div class="card"><h2>Track 2 · Architecture Comparison (corpus_v3, 2200 steps)</h2><div id="t2"></div></div>
<div class="card"><h2>Track 3 · Curriculum &amp; Continuation (corpus_v3)</h2><div id="t3"></div></div>
<div class="card"><h2>Track 4C / Track 6 · Width &amp; Depth Scaling &amp; Growth Runs</h2><div id="t4s"></div></div>
<script>
const D = {data_js};
document.getElementById('t5').innerHTML = '<table><thead><tr><th>Model</th><th>Smooth</th><th>Steps</th><th>PPL</th><th>Seen</th><th>Prose</th><th>Eff Units</th><th>Math</th><th>Drone QA</th><th>Peak Gating</th><th>Excess / Raw Flip</th></tr></thead><tbody>' +
  D.track5.map(r => `<tr><td><code>${{r.label}}</code></td><td>${{r.smoothing.toFixed(2)}}</td><td>${{r.steps}}</td><td><b>${{r.overall_ppl}}</b></td><td>${{r.seen_tok_ppl??'—'}}</td><td>${{r.prose_ppl}}</td><td>${{r.eff_units_last!=null?r.eff_units_last.toFixed(1):'—'}}</td><td>${{r.math_exact}}/${{r.math_total}}</td><td>${{(100*r.drone_qa).toFixed(1)}}%</td><td>${{r.peak_gate_ratio!=null?`<b>${{r.peak_gate_ratio.toFixed(2)}}×</b> (k=${{r.peak_gate_k}})`:'—'}}</td><td>${{r.peak_excess_flip!=null?`${{(100*r.peak_excess_flip).toFixed(1)}}%@${{r.peak_excess_alpha}}`:'—'}} / ${{r.peak_raw_flip!=null?`${{(100*r.peak_raw_flip).toFixed(1)}}%@${{r.peak_raw_alpha}}`:'—'}}</td></tr>`).join('') + '</tbody></table>';
document.getElementById('t2').innerHTML = '<table><thead><tr><th>Arm</th><th>Params</th><th>Strict</th><th>Smooth</th><th>PPL</th><th>Seen PPL</th><th>Prose</th><th>L6 R</th><th>Cen R</th><th>Diff R</th><th>ΔCE</th><th>Drone</th><th>Bind Exact</th></tr></thead><tbody>' +
  D.track2.map(r => {{ const m=r.meta,e=r.eval; return `<tr><td><code>${{m.arm}}</code></td><td>${{m.parameters.toLocaleString()}}</td><td>${{m.strict?'yes':(m.semi?'semi':'no')}}</td><td>${{(r.smoothing??m.smoothing??0).toFixed(2)}}</td><td><b>${{e.overall_ppl}}</b></td><td>${{e.seen_tok_ppl??'—'}}</td><td>${{e.prose_ppl}}</td><td>${{e.l6_rank.toFixed(2)}}</td><td>${{e.l6_centered_rank??'—'}}</td><td>${{e.l6_diff_rank??'—'}}</td><td>${{e.attention_delta_ce.toFixed(3)}}</td><td>${{e.domain_drone_nll.toFixed(3)}}</td><td>${{(100*e.probes.binding.exact_rate).toFixed(1)}}%</td></tr>`; }}).join('') + '</tbody></table>';
document.getElementById('t3').innerHTML = '<table><thead><tr><th>Arm</th><th>Schedule</th><th>Seed</th><th>Steps</th><th>PPL</th><th>Seen</th><th>Rank</th><th>Drone QA</th><th>Ctrl QA</th><th>Bind</th><th>Belief</th><th>Math</th></tr></thead><tbody>' +
  D.track3.map(r => {{ const m=r.meta,e=r.eval,p=e.probes; return `<tr><td><code>${{m.arm}}${{m.tag?' ('+m.tag+')':''}}</code></td><td><code>${{r.schedule}}</code></td><td>${{m.seed}}</td><td>${{r.steps}}</td><td><b>${{e.overall_ppl}}</b></td><td>${{e.seen_tok_ppl??'—'}}</td><td>${{e.l6_rank.toFixed(2)}}</td><td>${{(100*p.domain_drone_qa.exact_rate).toFixed(1)}}%</td><td>${{(100*p.domain_control_qa.exact_rate).toFixed(1)}}%</td><td>${{p.binding.whole_families}}/${{p.binding.families}} (${{(100*p.binding.exact_rate).toFixed(1)}}%)</td><td><b>${{p.belief.whole_families}}/${{p.belief.families}} (${{(100*p.belief.exact_rate).toFixed(1)}}%)</b></td><td>${{p.math_skills.exact}}/${{p.math_skills.prompts}}</td></tr>`; }}).join('') + '</tbody></table>';
document.getElementById('t4s').innerHTML = '<table><thead><tr><th>Run</th><th>Params</th><th>Strict</th><th>Steps</th><th>L2 PPL</th><th>L4 PPL</th><th>L6 PPL</th><th>L8 PPL</th><th>L6 Rank</th><th>Drone QA</th><th>Bind</th><th>Belief</th><th>Math</th></tr></thead><tbody>' +
  D.scale.map(r => {{ const m=r.meta,e=r.eval,x=r.early_exits||{{}},p=e.probes; return `<tr><td><code>${{m.arm}}${{m.tag?'_'+m.tag:''}} s${{m.seed}}</code></td><td>${{m.parameters.toLocaleString()}}</td><td>${{m.strict?'yes':'semi'}}</td><td>${{r.steps}}</td><td>${{x.L2?x.L2.overall_ppl:'—'}}</td><td><b>${{x.L4?x.L4.overall_ppl:'—'}}</b></td><td><b>${{x.L6?x.L6.overall_ppl:'—'}}</b></td><td><b>${{x.L8?x.L8.overall_ppl:'—'}}</b></td><td>${{e.l6_rank.toFixed(2)}}</td><td>${{(100*p.domain_drone_qa.exact_rate).toFixed(1)}}%</td><td>${{p.binding.whole_families}}/${{p.binding.families}} (${{(100*p.binding.exact_rate).toFixed(1)}}%)</td><td>${{p.belief.whole_families}}/${{p.belief.families}} (${{(100*p.belief.exact_rate).toFixed(1)}}%)</td><td>${{p.math_skills.exact}}/${{p.math_skills.prompts}}</td></tr>`; }}).join('') + '</tbody></table>';
</script></body></html>"""
    (SUMMARY_DIR / 'index.html').write_text(html_doc, encoding='utf-8')

    # HF-ready Model Card.
    model_card = [
        '---',
        'language:',
        '- en',
        'license: mit',
        'tags:',
        '- positive-neural-networks',
        '- completely-positive',
        '- semi-nonnegative',
        '- mechanistic-interpretability',
        '- curriculum-learning',
        '- layerskip',
        'datasets:',
        '- sanjuhs/positive-nn-experiments-corpora',
        '---',
        '',
        '# Positive & Semi-Nonnegative Language Models (Tracks 1–6)',
        '',
        'Checkpoints and experimental telemetry from `sanjuhs/world-model-test` exploring strictly nonnegative zero-subtraction **DualRail CP PGD** (dense & sparse `topk`/`divwta`), **Semi-Nonnegative (`down >= 0`)**, and **Signed ReLU** causal Transformer LMs trained with paired-family decoupled optimization, competence-gated curriculum learning, progressive depth growth (`2L→4L→6L[→8L]`), LayerSkip early exits, and `reasoning_boost` Stage-4 continuation on `corpus_v3` (`vocab=2048`).',
        '',
        '## Key Checkpoints & Headline Results',
        '',
        '| Checkpoint | Params | Constraints | Overall PPL | Seen PPL | Key Capability |',
        '|---|---:|---|---:|---:|---|',
        '| `t2_nonneg_dualrail_cp_pgd_s101` | 443k | 100% strict zero-sub (`W,h,logits >= 0`) | 3.994 | 2.274 | Prose PPL 3.628, Cen Rank 30.6, Diff Rank 20.4 |',
        '| `t2_nonneg_dualrail_cp_pgd__smooth_curriculum_s101` | 443k | 100% strict zero-sub | 4.723 | 2.702 | Binding exact 49.4%, Prose PPL 4.429, Drone QA 28.8% |',
        '| `t5_dualrail_cp_divwta__smooth_curriculum_s101` | 443k | 100% strict zero-sub (`divwta g=16`) | 4.463 | 2.626 | Prose 4.184, Math 6/80, 2.55× gating, 57.8% excess steering |',
        '| `t4_dualrail_cp_w64_grow_ls_ext1800_s101` | 683k | 100% strict zero-sub + LayerSkip | 5.511 (L4: 5.572) | 3.305 | Dense strict Cen Rank 37.0 / Uncen 17.8, Bind 42.2% |',
        '| `t6_dualrail_cp_w64_divwta_grow_ls_s101` | 683k | 100% strict zero-sub (`divwta g=16`) + LayerSkip | 5.689 (L2: 5.940) | 3.227 | Record strict Cen Rank 40.0 / Uncen 18.9, eff_units 66.7 |',
        '| `t2_semi_down__smooth_curriculum_ext5400_s101` | 417k | Semi (`down >= 0`) | 4.887 | 2.194 | Belief 8/48 whole (75%), 7.79× gating, 78.1% steering |',
        '| `t4_semi_w128_grow_ls_ext2700_s101` | 1.40M | Semi (`down >= 0`) + LayerSkip | 4.575 (L4: 4.294) | 2.240 | Belief 13/48 whole (78.1%), 7.22× gating (coll=-0.002) |',
        '| `t4_semi_w128_grow_ls_s202` | 1.40M | Semi (`down >= 0`) + LayerSkip | 4.429 (L4: 4.219) | 2.130 | Best LayerSkip L2=4.558 / L4=4.219, 80.4% steering |',
        '| `t6_semi_w128_8L_grow_ls_boost2700_s101` | 1.77M | Semi (`down >= 0`) 8L + LayerSkip + `reasoning_boost` | 4.762 (L4: 4.228) | 2.330 | Bind 19/80 s12 / 18/80 s34, Math 13/80, 11.48× gating |',
        '| `t6_semi_w192_grow_ls_s101` | 2.94M | Semi (`down >= 0`) 6L + LayerSkip | 4.677 (L2: 4.526) | 2.234 | 100.0% Drone QA, record Cen Rank 60.7, Math 6/80 |',
        '',
        '## Limitations & Provenance',
        '',
        '- Trained on synthetic, shortcut-audited `corpus_v3` (4M train tokens) for mechanistic research — not general-purpose chat models.',
        '- Strict PGD arms use `label_smoothing=0.03` and temperature cap `<=2.0` to avoid unbounded CE on unseen validation tokens; original Signed/Semi baselines used `smoothing=0.0`, and Track 5 adds matched `smoothing=0.03` controls (`tag=s3`).',
        '- Full metrics, code, and reproduction tests live in `https://github.com/sanjuhs/world-model-test`.',
        '',
    ]
    (RUNS / 'MODEL_CARD.md').write_text('\n'.join(model_card), encoding='utf-8')
    print(f'Wrote summary/README.md, summary/index.html, summary/results.json, EXPERIMENTS_SUMMARY.md, MODEL_CARD.md')
    return payload


if __name__ == '__main__':
    build_all()
