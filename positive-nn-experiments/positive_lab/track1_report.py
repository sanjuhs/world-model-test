"""Aggregate Track 1A, 1B (incl. 3-seed), 1C, and 1C-v2 results into results.json, README.md, and index.html."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

from .progression import RUNS, write_json

OUT = RUNS / 'track1'
BINDING_DIR = OUT / 'binding'
SPEAKER_DIR = OUT / 'padded_speakers'
SPEAKER_V2_DIR = OUT / 'padded_speakers_v2'


def _load_runs(folder: Path) -> list[dict]:
    if not folder.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(folder.glob('*.json')) if p.name != 'results.json']


def _speaker_table(runs: list[dict], title: str) -> list[str]:
    if not runs:
        return []
    lines = [
        f'## {title}',
        '',
        '| Arm | Seed | Params | Familiar /400 | New Names /400 | OOD Pad /400 | Nonce /400 | Fam Choice | OOD Choice | Nonce Choice | L Rank | Top-1 E | Prose/QA Clip | Time (s) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in runs:
        m = r['meta']
        sc = r['scores']
        fam = sc['familiar_padded']
        new = sc['new_names_padded']
        ood = sc['ood_padding']
        non = sc['nonce_binding']
        lines.append(
            f"| `{m['arm']}` | {m['seed']} | {m['parameters']:,} | "
            f"**{fam['whole_groups']}** ({100*fam['whole_rate']:.1f}%) | "
            f"{new['whole_groups']} ({100*new['whole_rate']:.1f}%) | "
            f"{ood['whole_groups']} ({100*ood['whole_rate']:.1f}%) | "
            f"{non['whole_groups']} ({100*non['whole_rate']:.1f}%) | "
            f"{100*fam['choice_rate']:.1f}% | {100*ood['choice_rate']:.1f}% | "
            f"{100*non['choice_rate']:.1f}% | "
            f"{fam.get('rank', 0):.2f} | {100*fam.get('top1_energy', 0):.1f}% | "
            f"{100*r['prose_clip_rate']:.0f}% / {100*r['qa_clip_rate']:.0f}% | "
            f"{r['elapsed_seconds']:.1f} |"
        )
    lines += [
        '',
        f'### {title} — Role Balance (Requester vs. Declarative Exact Accuracy)',
        '',
        '| Arm | Seed | Fam Req / Decl | New Req / Decl | OOD Req / Decl | Nonce Req / Decl |',
        '|---|---:|:---:|:---:|:---:|:---:|',
    ]
    for r in runs:
        m = r['meta']
        sc = r['scores']
        fmt = lambda s: f"{100*s['requester_acc']:.1f}% / {100*s['declarative_acc']:.1f}%"
        lines.append(
            f"| `{m['arm']}` | {m['seed']} | {fmt(sc['familiar_padded'])} | "
            f"{fmt(sc['new_names_padded'])} | {fmt(sc['ood_padding'])} | {fmt(sc['nonce_binding'])} |"
        )
    lines.append('')
    return lines


def build_markdown(binding_runs: list[dict], speaker_runs: list[dict], speaker_v2_runs: list[dict]) -> str:
    lines = [
        '# Track 1 · Binding, Role-Split Induction Attention & Syntactically Padded Speakers',
        '',
        'All runs are isolated from archived Phase 0–1.5 scripts. Track 1A/1B gate: **>= 361/450** complete 3-owner `brief` scenes (all 6 prompts right across both clause orders). Track 1C / 1C-v2 require all 4 counterfactual prompts right (both owner swaps × both queried foods) with zero explicit word-equality feature.',
        '',
        '## Track 1A & 1B · Mixed-Length Owner Retrieval',
        '',
        '| Arm | Seed | Params | Strict | Semi | 3_brief /450 | Prompts /2700 | Middle /900 | Cycle Both /450 | 4_brief /450 | L8 Rank | Top-1 Energy | Time (s) | Gate |',
        '|---|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|',
    ]
    by_arm: dict[str, list[dict]] = {}
    for r in binding_runs:
        m = r['meta']
        by_arm.setdefault(m['arm'], []).append(r)
        sc = r['final']['scores']
        d = r['final']['diag']
        s3 = sc['3']['brief']
        s4 = sc['4']['brief']
        gate = 'PASS' if r['passed_gate'] else 'FAIL'
        lines.append(
            f"| `{m['arm']}` | {m['seed']} | {m['parameters']:,} | "
            f"{'yes' if m.get('strict') else 'no'} | {'yes' if m.get('semi') else 'no'} | "
            f"**{s3['scenes']}** ({100*s3['scenes']/s3['n_scenes']:.1f}%) | "
            f"{s3['correct']} | {d['middle_correct']} | {d['cycle_both_scenes']} | "
            f"{s4['scenes']} | {d['final_rank']:.2f} | {100*d['top1_energy']:.1f}% | "
            f"{r['elapsed_seconds']:.1f} | **{gate}** |"
        )

    multi = {k: v for k, v in by_arm.items() if len(v) >= 2}
    if multi:
        lines += [
            '',
            '### Multi-Seed Track 1B Confirmation Summary',
            '',
            '| Arm | Seeds | Passed | 3_brief Median (Min–Max) | 4_brief Median (Min–Max) | Cycle Both Median | Rank Median |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for arm, rows in sorted(multi.items()):
            s3s = [r['final']['scores']['3']['brief']['scenes'] for r in rows]
            s4s = [r['final']['scores']['4']['brief']['scenes'] for r in rows]
            cbs = [r['final']['diag']['cycle_both_scenes'] for r in rows]
            rks = [r['final']['diag']['final_rank'] for r in rows]
            passed = sum(1 for r in rows if r['passed_gate'])
            lines.append(
                f"| `{arm}` | {len(rows)} | {passed}/{len(rows)} | "
                f"**{median(s3s):.1f}** ({min(s3s)}–{max(s3s)}) | "
                f"**{median(s4s):.1f}** ({min(s4s)}–{max(s4s)}) | "
                f"{median(cbs):.1f} | {median(rks):.2f} |"
            )

    lines += [
        '',
        '### Track 1A/1B Frame Breakdown (Complete Scenes /450)',
        '',
        '| Arm | Seed | 2_brief | 3_short | 3_full | 3_long | 3_alt | 3_brief | 4_brief | Same-All-3 /900 | Distinct-All-3 /900 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in binding_runs:
        m = r['meta']
        sc = r['final']['scores']
        d = r['final']['diag']
        lines.append(
            f"| `{m['arm']}` | {m['seed']} | {sc['2']['brief']['scenes']} | "
            f"{sc['3']['short']['scenes']} | {sc['3']['full']['scenes']} | "
            f"{sc['3']['long']['scenes']} | {sc['3']['alternate']['scenes']} | "
            f"{sc['3']['brief']['scenes']} | {sc['4']['brief']['scenes']} | "
            f"{d['same_all3_stories']} | {d['distinct_all3_stories']} |"
        )

    lines.append('')
    lines += _speaker_table(speaker_runs, 'Track 1C · Syntactically Padded Balanced Speakers (v1, Untied, 3k steps)')
    lines += _speaker_table(speaker_v2_runs, 'Track 1C-v2 · Tied Embeddings + 6L ALL-ALiBi + Decoupled Clipping (6k steps)')
    return '\n'.join(lines)


def build_html(summary: dict) -> str:
    payload = json.dumps(summary)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Track 1 · Binding, Role-Split Attention &amp; Padded Speakers</title>
<style>
  :root {{ --bg:#0f1117; --card:#171a24; --ink:#e8ecf4; --muted:#9aa3b2; --accent:#4cc9f0; --ok:#38d39f; --bad:#f26b6b; --border:#272c3c; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); margin:0; padding:24px; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  p.sub {{ color:var(--muted); margin:0 0 20px; font-size:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:20px; overflow-x:auto; }}
  h2 {{ margin:0 0 12px; font-size:17px; color:var(--accent); }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--border); text-align:right; white-space:nowrap; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  .bar-wrap {{ background:#222738; border-radius:4px; height:14px; width:140px; display:inline-block; overflow:hidden; vertical-align:middle; margin-right:6px; }}
  .bar {{ height:100%; background:var(--accent); }}
  .bar.ok {{ background:var(--ok); }}
  .bar.bad {{ background:var(--bad); }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:99px; font-size:11px; font-weight:600; }}
  .pill.ok {{ background:rgba(56,211,159,.15); color:var(--ok); }}
  .pill.bad {{ background:rgba(242,107,107,.15); color:var(--bad); }}
</style>
</head>
<body>
<h1>Track 1 · Binding, Role-Split Induction Attention &amp; Padded Speakers</h1>
<p class="sub">Offline dashboard from verified Track 1A, 1B (incl. 3-seed confirmation), 1C, and 1C-v2 JSON outputs.</p>
<div class="card"><h2>Track 1A &amp; 1B · Mixed-Length Owner Retrieval</h2><div id="binding-tbl"></div></div>
<div class="card"><h2>Track 1C (v1) · Padded Balanced Speakers</h2><div id="speaker-tbl"></div></div>
<div class="card"><h2>Track 1C-v2 · Tied Embeddings + 6L ALL-ALiBi + Decoupled Clipping</h2><div id="speaker-v2-tbl"></div></div>
<script>
const DATA = {payload};
function bar(pct, ok) {{
  const cls = ok ? 'bar ok' : (pct > 25 ? 'bar' : 'bar bad');
  return `<span class="bar-wrap"><span class="${{cls}}" style="width:${{Math.min(100, pct)}}%"></span></span>${{pct.toFixed(1)}}%`;
}}
const bRows = DATA.binding.map(r => {{
  const s3 = r.final.scores['3'].brief, s4 = r.final.scores['4'].brief, d = r.final.diag;
  const pct = 100 * s3.scenes / s3.n_scenes;
  return `<tr>
    <td><code>${{r.meta.arm}}</code> (s${{r.meta.seed}})</td>
    <td>${{r.meta.strict ? 'Strict' : (r.meta.semi ? 'Semi' : 'Signed')}}</td>
    <td>${{bar(pct, r.passed_gate)}}</td>
    <td>${{s3.scenes}}/${{s3.n_scenes}}</td>
    <td>${{d.cycle_both_scenes}}/450</td>
    <td>${{s4.scenes}}/450</td>
    <td>${{d.final_rank.toFixed(2)}}</td>
    <td>${{(100*d.top1_energy).toFixed(1)}}%</td>
    <td><span class="pill ${{r.passed_gate?'ok':'bad'}}">${{r.passed_gate?'PASS':'FAIL'}}</span></td>
  </tr>`;
}}).join('');
document.getElementById('binding-tbl').innerHTML = `<table><thead><tr>
  <th>Arm</th><th>Constraint</th><th>3_brief</th><th>Scenes</th><th>Cycle Both</th><th>4_brief</th><th>Rank</th><th>Top-1 E</th><th>Gate</th>
</tr></thead><tbody>${{bRows}}</tbody></table>`;

function renderSpeaker(elId, rows) {{
  if (!rows.length) {{ document.getElementById(elId).innerHTML = '<p style="color:var(--muted)">No runs yet.</p>'; return; }}
  const html = rows.map(r => {{
    const sc = r.scores, fam = sc.familiar_padded, nw = sc.new_names_padded, ood = sc.ood_padding, non = sc.nonce_binding;
    return `<tr>
      <td><code>${{r.meta.arm}}</code> (s${{r.meta.seed}})</td>
      <td>${{r.meta.tied_emb ? 'tied' : 'untied'}}</td>
      <td>${{bar(100*fam.whole_rate, fam.whole_rate>=0.8)}}</td>
      <td>${{bar(100*nw.whole_rate, nw.whole_rate>=0.8)}}</td>
      <td>${{bar(100*ood.whole_rate, ood.whole_rate>=0.8)}}</td>
      <td>${{bar(100*non.whole_rate, non.whole_rate>=0.8)}}</td>
      <td>${{(fam.rank||0).toFixed(2)}}</td>
    </tr>`;
  }}).join('');
  document.getElementById(elId).innerHTML = `<table><thead><tr>
    <th>Arm</th><th>Emb</th><th>Familiar</th><th>New Names</th><th>OOD Pad</th><th>Nonce</th><th>L Rank</th>
  </tr></thead><tbody>${{html}}</tbody></table>`;
}}
renderSpeaker('speaker-tbl', DATA.padded_speakers || []);
renderSpeaker('speaker-v2-tbl', DATA.padded_speakers_v2 || []);
</script>
</body>
</html>
"""


def main() -> None:
    binding_runs = _load_runs(BINDING_DIR)
    speaker_runs = _load_runs(SPEAKER_DIR)
    speaker_v2_runs = _load_runs(SPEAKER_V2_DIR)
    summary = dict(binding=binding_runs, padded_speakers=speaker_runs, padded_speakers_v2=speaker_v2_runs)
    write_json(OUT / 'results.json', summary)
    (OUT / 'README.md').write_text(build_markdown(binding_runs, speaker_runs, speaker_v2_runs), encoding='utf-8')
    (OUT / 'index.html').write_text(build_html(summary), encoding='utf-8')
    print(f'Wrote {OUT}/results.json, README.md, index.html ({len(binding_runs)} binding, {len(speaker_runs)} 1C, {len(speaker_v2_runs)} 1C-v2 runs)')


if __name__ == '__main__':
    main()
