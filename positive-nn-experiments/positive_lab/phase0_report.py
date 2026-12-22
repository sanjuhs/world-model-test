"""Evaluate the four final Phase 0 checkpoints and apply the conjunctive screen."""
import argparse
import json
import math
from pathlib import Path

import torch

from . import phase0_binding as binding, phase0_health as health
from . import phase0_train as train, progression as p
from .phase0_model import KINDS, STRICT

OUT = train.OUT
GATES = ('perplexity', 'deep_attention', 'context', 'binding')


def combine(kind, seed, language, retrieval):
    """No borrowing a metric from a different task, seed or architecture."""
    if kind not in KINDS or (retrieval['kind'], retrieval['seed']) != (kind, seed):
        raise ValueError('Mismatched binding model')
    if (retrieval['split'], retrieval['regime']) != ('val', 'mixed'):
        raise ValueError('Expected mixed validation binding')
    detail = retrieval['scores']['3']['brief']
    if (detail['n_scenes'] != 450 or not 0 <= detail['scenes'] <= 450
            or retrieval['primary'] != detail['scenes'] / 450):
        raise ValueError('Bad binding denominator')
    if (language['targets'] != 256834 or len(language['vo_ranks']) != 8 or
            min(language['vo_ranks'][1:]) != language['min_deep_vo_rank']):
        raise ValueError('Incomplete language validation')
    metrics = ('ppl', 'prose_ppl', 'bigram_ppl', 'bigram_prose_ppl', 'delta_ce',
               'delta_ce_l3', 'state_rank', 'gain8', 'prose_gain8')
    if not all(math.isfinite(x) for x in [*language['vo_ranks'], *(language[k] for k in metrics)]):
        raise ValueError('Nonfinite result')
    gates = health.gates(language)
    if gates != language['gates']:
        raise ValueError('Inconsistent language scores')
    gates['binding'] = retrieval['primary'] > .8
    return dict(gates=gates, eligible=kind in STRICT, passed=kind in STRICT and all(gates.values()))


def decision(rows):
    if len(rows) != len(KINDS) or {r['kind'] for r in rows} != set(KINDS):
        return 'pending'
    if len({r['seed'] for r in rows}) != 1:
        raise ValueError('Mixed seeds')
    if any(r['kind'] in STRICT and all(r['gates'][k] for k in GATES) for r in rows):
        return 'replicate'
    return 'pause'


def language_score(net, rec, *, recompute=False):
    spec = rec['spec']
    key = dict(kind=spec['kind'], seed=spec['seed'], checkpoint_sha256=rec['sha256'],
               protocol_sha256=train.digest(p.ROOT/'PHASE0.md'), inputs=health._inputs())
    path = OUT / f"{spec['kind']}_{spec['seed']}.health.json"
    if path.is_file() and not recompute:
        data = json.loads(path.read_text())
        if data['key'] != key or data['health']['inputs'] != key['inputs']:
            raise ValueError('Stale metrics, check inputs and use --recompute')
        return data['health']
    result = health.evaluate_v1(net, also_l3=True)
    if result['inputs'] != key['inputs']:
        raise ValueError('Changed evaluation inputs')
    p.write_json(path, dict(key=key, health=result))
    return result


def score(kind, seed, recompute):
    net, rec = train.load(kind, seed)
    retrieval = binding.verified_record(kind, seed)
    if rec['spec']['sources']['phase0_model.py'] != retrieval['model_sha256']:
        raise ValueError('Different binding and LM implementations')
    language = language_score(net, rec, recompute=recompute)
    return dict(kind=kind, seed=seed, parameters=rec['parameters'], spec=rec['spec'],
                lm_sha256=rec['sha256'], health=language, retrieval=retrieval,
                **combine(kind, seed, language, retrieval))


def failures(row):
    h, b = row['health'], row['retrieval']
    issues = []
    for metric, limit, name in [('ppl', min(55, h['bigram_ppl']), 'overall PPL'),
                                 ('prose_ppl', min(30, h['bigram_prose_ppl']), 'prose PPL')]:
        if h[metric] >= limit:
            issues.append(f"{name} {h[metric]:.2f} must be below {limit:g}")
    low = [str(i) for i, v in enumerate(h['vo_ranks'], 1) if i >= 2 and v <= 5]
    if low:
        issues.append('VO rank at or below 5 in layer(s) ' + ', '.join(low))
    if h['delta_ce'] <= .15:
        issues.append(f"mean replacement ΔCE {h['delta_ce']:+.4f} must exceed +0.15")
    if h['state_rank'] <= 10:
        issues.append(f"layer 8 rank {h['state_rank']:.2f} must exceed 10")
    if h['gain8'] < .020:
        issues.append(f"overall context gain {h['gain8']:+.5f} must reach +0.020")
    if h['prose_gain8'] <= 0:
        issues.append(f"prose context gain {h['prose_gain8']:+.5f} must be positive")
    if b['primary'] <= .8:
        issues.append(f"{b['scores']['3']['brief']['scenes']}/450 complete scenes, at least 361 needed")
    return issues


def markdown(report):
    rows = report['results']
    title = {'pending': 'Pending remaining results', 'pause': 'Pause before scaling',
             'replicate': 'A strict model passed the screen. Replicate before scaling'}[report['decision']]
    lines = ['# Phase 0 · ' + title, '',
             f"Seed {report['seed']} · 64 channels · 4 heads · 8 fixed layers · "
             '10,001,748 shuffled v1 training targets per language model. Validation only. '
             'The Transformer and semi-nonnegative network are controls. Only the two fully '
             'nonnegative models are eligible. All four checks must pass in the same row.', '',
             '| Model | Parameters | Language | Deep attention | State and context | Binding |',
             '|---|---:|---|---|---|---|']
    for r in rows:
        labels = ['Pass' if r['gates'][k] else 'Fail' for k in GATES]
        lines.append(f"| {r['kind']} | {r['parameters']:,} | " + ' | '.join(labels) + ' |')
    if not rows:
        return '\n'.join(lines) + '\n'
    base = rows[0]['health']
    lines += ['', '## What held back the strict models', '']
    for r in rows:
        if r['eligible']:
            lines += [f"**{r['kind']}**", '']
            lines += ['- ' + s + '.' for s in failures(r)] or ['Passed every threshold.']
            lines += ['']
    lines += ['## Language and mechanism', '',
              f"The previous-token baseline scored {base['bigram_ppl']:.3f} overall and "
              f"{base['bigram_prose_ppl']:.3f} on prose. The screen also requires below 55 and "
              f"30, respectively. Lower perplexity is better. All models use the same {base['targets']:,} "
              f"validation targets including {base['prose_targets']:,} prose tokens.", '',
              '| Model | Overall PPL | Prose PPL | Min VO rank L2–8 | ΔCE L2–8 | ΔCE L3–8 | L8 rank | Top energy | Gain 8 | Prose gain 8 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        h = r['health']
        lines.append(f"| {r['kind']} | {h['ppl']:.3f} | {h['prose_ppl']:.3f} | {h['min_deep_vo_rank']:.2f} "
                     f"| {h['delta_ce']:+.4f} | {h['delta_ce_l3']:+.4f} | {h['state_rank']:.2f} "
                     f"| {h['state_top_energy']:.1%} | {h['gain8']:+.5f} | {h['prose_gain8']:+.5f} |")
    s = base['suffix8']
    lines += ['', 'ΔCE is the loss increase after replacing attention updates with fixed training means. '
              'Positive values indicate useful variation. L3–8 is a secondary check. VO rank measures the '
              'spectrum of the effective weight product. A low value alone cannot establish constant outputs.', '',
              f"Gain 8 compares matched validation positions with identical final eight tokens "
              f"({s['total']['n']:,} positions, {s['by_mode']['lm']['n']:,} prose). "
              'Many earlier prefixes are also identical. A positive value means the correct earlier context '
              'helped on this subset. The suffix-only negative control has zero gain. All differences are '
              'in nats per token.', '', '## Complete scenes versus individual prompts', '',
              'Separate copies were trained from scratch on mixed-length retrieval. A scene needs six '
              'correct answers for the three owners across both clause orders. Only the brief question '
              'on three owners counts toward the gate.', '',
              '| Model | Three brief scenes | Three brief prompts | Three full scenes | Four brief scenes |',
              '|---|---:|---:|---:|---:|']
    for r in rows:
        scores = r['retrieval']['scores']
        b = scores['3']['brief']
        lines.append(f"| {r['kind']} | {b['scenes']}/450 ({b['scenes']/450:.2%}) | "
                     f"{b['correct']}/{b['prompts']} ({b['correct']/b['prompts']:.2%}) | "
                     f"{scores['3']['full']['scenes']}/450 | {scores['4']['brief']['scenes']}/450 |")
    lines += ['', 'This one-seed pilot combines several repairs and varies the parameter count. '
              'It can exclude a configuration under these rules. It cannot identify a unique root cause, '
              'prove a general limitation of positive models or establish reliability across seeds.', '',
              '[Methods and thresholds](../../PHASE0.md) · [Full results and hashes](results.json) · '
              '[Archived model check](../phase0_legacy/README.md) · [Layer measurements](layers/)', '',
              f"[Binding errors and name swaps](../phase0_binding/errors_{report['seed']}.md) · "
              '[Passage controls](../phase0_evidence/README.md) · [Temperature check](confidence/README.md)', '']
    return '\n'.join(lines)


def run(seed, recompute=False):
    rows = []
    for kind in KINDS:
        if not all((root/f'{kind}_{seed}.json').exists() for root in (OUT, binding.OUT)):
            print('Pending', kind, flush=True)
            continue
        row = score(kind, seed, recompute)
        rows.append(row)
        print(kind, row['gates'], flush=True)
    for field in ('training_sha256', 'validation_sha256'):
        if len({r['retrieval'][field] for r in rows}) > 1:
            raise ValueError('Unpaired binding inputs')
    report = dict(seed=seed, decision=decision(rows), results=rows,
                  report_sha256=train.digest(Path(__file__)),
                  protocol_sha256=train.digest(p.ROOT/'PHASE0.md'))
    OUT.mkdir(exist_ok=True, parents=True)
    p.write_json(OUT/'results.json', report)
    temp = OUT/'README.pending'
    temp.write_text(markdown(report))
    temp.replace(OUT/'README.md')
    print(report['decision'], flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.seed, args.recompute)
