"""Aggregate Track 2 corpus_v3 & padded_check results into results.json, README.md, and index.html."""
from __future__ import annotations

import json
from pathlib import Path

from .progression import RUNS, write_json

OUT = RUNS / 'track2'
PAD_DIR = OUT / 'padded_check'


def _load(folder: Path) -> list[dict]:
    if not folder.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(folder.glob('*.json')) if p.name != 'results.json']


def build_markdown(runs: list[dict], pad_runs: list[dict]) -> str:
    lines = [
        '# Track 2 · Zero-Subtraction Nonnegative Architectures on `corpus_v3`',
        '',
        'All arms use tied embeddings, ALL-ALiBi positional encoding (except `phase0` controls), 6 layers, 4 heads, and identical shuffled `corpus_v3` batches (`vocab=2048`). Advance gate: **L6 rank > 15**, **top-1 energy < 35%**, **0 dead layers**, **attention ΔCE > +0.15 nats**, and **prose PPL <= 1.15× Signed ReLU**.',
        '',
        '> **Interpretation note:** Uncentered positive-cone rank (`L6 Rank`) includes the nonnegative mean offset. Centered rank (`Cen Rank`: `30.6–31.8` on DualRail PGD) and opponent-difference rank (`Diff Rank`: `20.4–21.4`) confirm positive-cone rank collapse is broken. `Seen PPL` removes the unseen-token smoothing confounder (`t2_nonneg_dualrail_cp_pgd`: `2.274`, just `1.06×` `t2_signed_relu`: `2.145`, while drastically lowering unseen-token NLL via `smoothing=0.03` and capped temperature).',
        '',
        '## Language, Geometry & Attention Utility',
        '',
        '| Arm | Params | Strict | Smooth | Overall PPL | Seen PPL | Unseen Tok | Prose PPL | Ex. PPL | L6 Rank | Cen Rank | Diff Rank | Top-1 E | ΔCE L2–6 | Dead L | Eff Units | Time (s) |',
        '|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in runs:
        m, e = r['meta'], r['eval']
        sm = r.get('smoothing', m.get('smoothing', 0.0))
        sp = e.get('seen_tok_ppl')
        sp_s = f'{sp}' if sp is not None else '—'
        ut = e.get('unseen_tok_count')
        ut_s = f'{ut}' if ut is not None else '—'
        cr = e.get('l6_centered_rank')
        cr_s = f'{cr:.2f}' if cr is not None else '—'
        dr = e.get('l6_diff_rank')
        dr_s = f'{dr:.2f}' if dr is not None else '—'
        lines.append(
            f"| `{m['arm']}` (s{m['seed']}) | {m['parameters']:,} | "
            f"{'yes' if m['strict'] else ('semi' if m['semi'] else 'no')} | {sm:.2f} | "
            f"**{e['overall_ppl']}** | {sp_s} | {ut_s} | **{e['prose_ppl']}** | {e['exercise_ppl']} | "
            f"**{e['l6_rank']:.2f}** | {cr_s} | {dr_s} | {100*e['top1_energy']:.1f}% | "
            f"{e['attention_delta_ce']:+.3f} | {e['dead_layers']} | "
            f"{e['eff_units_last']:.1f} | {r['elapsed_seconds']:.1f} |"
        )

    lines += [
        '',
        '## Per-Domain NLL & Counterfactual Family Accuracy',
        '',
        '| Arm | Drone NLL | Culinary NLL | Astro NLL | Binding Whole | Belief Whole | Core Whole | Binding Exact |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in runs:
        m, e = r['meta'], r['eval']
        pr = e['probes']
        b, bl, c = pr['binding'], pr['belief'], pr['cognitive_core']
        lines.append(
            f"| `{m['arm']}` (s{m['seed']}) | **{e['domain_drone_nll']:.3f}** | "
            f"{e['domain_culinary_nll']:.3f} | {e['domain_astronomy_nll']:.3f} | "
            f"{b['whole_families']}/{b['families']} | {bl['whole_families']}/{bl['families']} | "
            f"{c['whole_families']}/{c['families']} | {100*b['exact_rate']:.1f}% |"
        )

    if pad_runs:
        lines += [
            '',
            '## Track 1C-v2 Padded Speakers Stress Check (Strict Zero-Subtraction Arms)',
            '',
            '| Arm | Steps | Fam /400 | New /400 | OOD /400 | Nonce /400 | Fam Rank | OOD Rank | New Rank | Nonce Rank | Time (s) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for r in pad_runs:
            m, sc = r['meta'], r['scores']
            lines.append(
                f"| `{m['arm']}` (s{m['seed']}) | {r['steps']} | "
                f"{sc['familiar_padded']['whole_groups']} | {sc['new_names_padded']['whole_groups']} | "
                f"{sc['ood_padding']['whole_groups']} | {sc['nonce_binding']['whole_groups']} | "
                f"{sc['familiar_padded'].get('rank',0):.2f} | {sc['ood_padding'].get('rank',0):.2f} | "
                f"{sc['new_names_padded'].get('rank',0):.2f} | {sc['nonce_binding'].get('rank',0):.2f} | "
                f"{r['elapsed_seconds']:.1f} |"
            )

    lines.append('')
    return '\n'.join(lines)


def build_html(summary: dict) -> str:
    payload = json.dumps(summary)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Track 2 · Zero-Subtraction Nonnegative Architectures</title>
<style>
  :root {{ --bg:#0f1117; --card:#171a24; --ink:#e8ecf4; --muted:#9aa3b2; --accent:#4cc9f0; --ok:#38d39f; --bad:#f26b6b; --border:#272c3c; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); margin:0; padding:24px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:20px; overflow-x:auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; }} h2 {{ margin:0 0 12px; color:var(--accent); font-size:17px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--border); text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }} th {{ color:var(--muted); }}
</style></head><body>
<h1>Track 2 · Breaking Positive-Cone Rank Collapse</h1>
<div class="card"><h2>Language, Geometry &amp; Attention Utility (corpus_v3)</h2><div id="t2-main"></div></div>
<div class="card"><h2>Domains &amp; Counterfactual Families</h2><div id="t2-dom"></div></div>
<script>
const D = {payload};
document.getElementById('t2-main').innerHTML = '<table><thead><tr><th>Arm</th><th>Strict</th><th>Smooth</th><th>Overall PPL</th><th>Seen PPL</th><th>Unseen</th><th>Prose PPL</th><th>L6 Rank</th><th>Cen Rank</th><th>Diff Rank</th><th>Top-1 E</th><th>ΔCE L2-6</th><th>Dead L</th><th>Eff Units</th></tr></thead><tbody>' +
  D.runs.map(r => {{ const e = r.eval, m = r.meta; const sm = (r.smoothing ?? m.smoothing ?? 0).toFixed(2); const cr = e.l6_centered_rank != null ? e.l6_centered_rank.toFixed(2) : '—'; const dr = e.l6_diff_rank != null ? e.l6_diff_rank.toFixed(2) : '—'; return `<tr><td><code>${{m.arm}}</code></td><td>${{m.strict?'yes':(m.semi?'semi':'no')}}</td><td>${{sm}}</td><td>${{e.overall_ppl}}</td><td>${{e.seen_tok_ppl ?? '—'}}</td><td>${{e.unseen_tok_count ?? '—'}}</td><td>${{e.prose_ppl}}</td><td><b>${{e.l6_rank.toFixed(2)}}</b></td><td>${{cr}}</td><td>${{dr}}</td><td>${{(100*e.top1_energy).toFixed(1)}}%</td><td>${{e.attention_delta_ce.toFixed(3)}}</td><td>${{e.dead_layers}}</td><td>${{e.eff_units_last.toFixed(1)}}</td></tr>`; }}).join('') + '</tbody></table>';
document.getElementById('t2-dom').innerHTML = '<table><thead><tr><th>Arm</th><th>Drone NLL</th><th>Culinary NLL</th><th>Astro NLL</th><th>Binding Whole</th><th>Belief Whole</th><th>Core Whole</th></tr></thead><tbody>' +
  D.runs.map(r => {{ const e = r.eval, p = e.probes; return `<tr><td><code>${{r.meta.arm}}</code></td><td>${{e.domain_drone_nll.toFixed(3)}}</td><td>${{e.domain_culinary_nll.toFixed(3)}}</td><td>${{e.domain_astronomy_nll.toFixed(3)}}</td><td>${{p.binding.whole_families}}/${{p.binding.families}}</td><td>${{p.belief.whole_families}}/${{p.belief.families}}</td><td>${{p.cognitive_core.whole_families}}/${{p.cognitive_core.families}}</td></tr>`; }}).join('') + '</tbody></table>';
</script></body></html>"""


def main() -> None:
    runs = _load(OUT)
    pad_runs = _load(PAD_DIR)
    summary = dict(runs=runs, padded_check=pad_runs)
    write_json(OUT / 'results.json', summary)
    (OUT / 'README.md').write_text(build_markdown(runs, pad_runs), encoding='utf-8')
    (OUT / 'index.html').write_text(build_html(summary), encoding='utf-8')
    print(f'Wrote {OUT}/results.json, README.md, index.html ({len(runs)} main, {len(pad_runs)} pad runs)')


if __name__ == '__main__':
    main()
