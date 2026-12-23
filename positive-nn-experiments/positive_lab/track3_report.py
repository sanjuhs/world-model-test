"""Aggregate Track 3 curriculum & decoupled optimization results into results.json, README.md, and index.html."""
from __future__ import annotations

import json
from pathlib import Path

from .progression import RUNS, write_json

OUT = RUNS / 'track3'


def _load(folder: Path) -> list[dict]:
    if not folder.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(folder.glob('*.json')) if p.name != 'results.json']


def build_markdown(runs: list[dict]) -> str:
    lines = [
        '# Track 3 · Paired-Family Decoupled Optimization & Curriculum on `corpus_v3`',
        '',
        'Compares `shuffled_coupled`, `shuffled_decoupled`, `hard_staged`, and `smooth_curriculum` with matched model capacities, budgets, and shortcut-audited `corpus_v3` splits.',
        '',
        '## Language, Geometry & Domain NLL',
        '',
        '| Arm | Schedule | Seed | Steps | Strict | PPL | Seen PPL | Prose PPL | L6 Rank | Top-1 E | ΔCE L2–6 | Drone NLL | Cul NLL | Astro NLL | Time (s) |',
        '|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in runs:
        m, e = r['meta'], r['eval']
        lines.append(
            f"| `{m['arm']}` | `{r['schedule']}` | {m['seed']} | {r['steps']} | "
            f"{'yes' if m['strict'] else ('semi' if m['semi'] else 'no')} | "
            f"**{e['overall_ppl']}** | {e.get('seen_tok_ppl', '—')} | {e['prose_ppl']} | "
            f"{e['l6_rank']:.2f} | {100*e['top1_energy']:.1f}% | {e['attention_delta_ce']:+.3f} | "
            f"**{e['domain_drone_nll']:.3f}** | {e['domain_culinary_nll']:.3f} | {e['domain_astronomy_nll']:.3f} | "
            f"{r['elapsed_seconds']:.1f} |"
        )

    lines += [
        '',
        '## Counterfactual Whole-Family & Domain QA Probes',
        '',
        '| Arm | Schedule | Seed | Bind All | Bind s1–2 | Bind s3–4 | Belief | Core | Math QA | Drone QA | Ctrl QA |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in runs:
        m, p = r['meta'], r['eval']['probes']
        def wf(k): return f"{p[k]['whole_families']}/{p[k]['families']}" if k in p else '—'
        def ex(k): return f"{p[k]['exact']}/{p[k]['prompts']}" if k in p else '—'
        lines.append(
            f"| `{m['arm']}` | `{r['schedule']}` | {m['seed']} | "
            f"**{wf('binding')}** | {wf('binding_s12')} | {wf('binding_s34')} | "
            f"**{wf('belief')}** | **{wf('cognitive_core')}** | "
            f"{ex('math_skills')} | {ex('domain_drone_qa')} | {ex('domain_control_qa')} |"
        )

    lines.append('')
    return '\n'.join(lines)


def build_html(summary: dict) -> str:
    payload = json.dumps(summary)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Track 3 · Curriculum &amp; Decoupled Optimization</title>
<style>
  :root {{ --bg:#0f1117; --card:#171a24; --ink:#e8ecf4; --muted:#9aa3b2; --accent:#4cc9f0; --border:#272c3c; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); margin:0; padding:24px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:20px; overflow-x:auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; }} h2 {{ margin:0 0 12px; color:var(--accent); font-size:17px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--border); text-align:right; white-space:nowrap; }}
  th:nth-child(-n+2), td:nth-child(-n+2) {{ text-align:left; }} th {{ color:var(--muted); }}
</style></head><body>
<h1>Track 3 · Paired-Family Curriculum on corpus_v3</h1>
<div class="card"><h2>Language, Geometry &amp; Domains</h2><div id="t3-lang"></div></div>
<div class="card"><h2>Counterfactual Whole-Family &amp; QA Probes</h2><div id="t3-qa"></div></div>
<script>
const D = {payload};
document.getElementById('t3-lang').innerHTML = '<table><thead><tr><th>Arm</th><th>Schedule</th><th>Seed</th><th>PPL</th><th>Seen PPL</th><th>L6 Rank</th><th>ΔCE</th><th>Drone NLL</th><th>Cul NLL</th><th>Astro NLL</th></tr></thead><tbody>' +
  D.runs.map(r => {{ const m=r.meta,e=r.eval; return `<tr><td><code>${{m.arm}}</code></td><td><code>${{r.schedule}}</code></td><td>${{m.seed}}</td><td>${{e.overall_ppl}}</td><td>${{e.seen_tok_ppl ?? '—'}}</td><td>${{e.l6_rank.toFixed(2)}}</td><td>${{e.attention_delta_ce.toFixed(3)}}</td><td>${{e.domain_drone_nll.toFixed(3)}}</td><td>${{e.domain_culinary_nll.toFixed(3)}}</td><td>${{e.domain_astronomy_nll.toFixed(3)}}</td></tr>`; }}).join('') + '</tbody></table>';
document.getElementById('t3-qa').innerHTML = '<table><thead><tr><th>Arm</th><th>Schedule</th><th>Seed</th><th>Bind All</th><th>Bind s1-2</th><th>Bind s3-4</th><th>Belief</th><th>Core</th><th>Math</th><th>Drone QA</th><th>Ctrl QA</th></tr></thead><tbody>' +
  D.runs.map(r => {{ const m=r.meta,p=r.eval.probes; const wf=k=>p[k]?`${{p[k].whole_families}}/${{p[k].families}}`:'—'; const ex=k=>p[k]?`${{p[k].exact}}/${{p[k].prompts}}`:'—'; return `<tr><td><code>${{m.arm}}</code></td><td><code>${{r.schedule}}</code></td><td>${{m.seed}}</td><td><b>${{wf('binding')}}</b></td><td>${{wf('binding_s12')}}</td><td>${{wf('binding_s34')}}</td><td><b>${{wf('belief')}}</b></td><td><b>${{wf('cognitive_core')}}</b></td><td>${{ex('math_skills')}}</td><td>${{ex('domain_drone_qa')}}</td><td>${{ex('domain_control_qa')}}</td></tr>`; }}).join('') + '</tbody></table>';
</script></body></html>"""


def main() -> None:
    runs = _load(OUT)
    summary = dict(runs=runs)
    write_json(OUT / 'results.json', summary)
    (OUT / 'README.md').write_text(build_markdown(runs), encoding='utf-8')
    (OUT / 'index.html').write_text(build_html(summary), encoding='utf-8')
    print(f'Wrote {OUT}/results.json, README.md, index.html ({len(runs)} runs)')


if __name__ == '__main__':
    main()
