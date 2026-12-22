"""Validate the fixed Phase 0.5 cohorts, compute independent decisions, and report."""
import json
import math
from pathlib import Path
from statistics import mean, median

import torch

from . import phase05_answers
from . import phase05_score as s, phase05_features as features, phase05_binding_report as binding

ROOT = s.ROOT
NAMES = {'semi_nonnegative': 'Semi', 'true_transformer': 'Transformer',
         'nonneg_cp': 'CP', 'nonneg_asym': 'Asymmetric', 'qk_only': 'Q/K only',
         'vo_only': 'V/O only', 'hybrid_03': 'Hybrid 0,3', 'hybrid_12': 'Hybrid 1,2'}
LOSSES = ('v1', 'prose', 'exercises', 'rare', 'frequent', 'v2', 'v2_prose', 'v2_exercises')


def summarize(row):
    h, v1, v2 = row['health'], row['v1'], row['v2']['language']
    matched, swaps = row['passage']['shuffled']['all'], row['passage']['assignments']
    qa = row['v2']['qa']['all']
    if (matched['full_hits'] - matched['control_hits'] != matched['full_only'] - matched['control_only']
            or swaps['n'] != 139 or (qa['n'], qa['groups']) != (636, 306)
            or v1['prose']['tokens'] != 102573 or v2['prose']['tokens'] != 137073
            or v1['rare']['tokens'] != 9853
            or abs(h['prose_ce']-v1['prose']['ce']) > 1.e-6):
        raise ValueError('Invalid validation cohort')
    groups = dict(v1=v1['all'], **{key:v1[key] for key in LOSSES[1:5]},
                  v2=v2['all'], v2_prose=v2['prose'], v2_exercises=v2['exercises'])
    result = {k:row[k] for k in ('kind', 'seed', 'bias', 'smoothing', 'parameters', 'sha256',
                                'bias_range', 'logit_scale', 'gates')}
    result.update({k:h[k] for k in ('state_rank', 'state_top_energy', 'gain8', 'prose_gain8',
                                    'delta_ce', 'delta_ce_l3', 'min_deep_vo_rank')})
    result.update(median_rank=median(h['vo_ranks'][1:]), matched=matched, swaps=swaps, qa=qa,
                  ce={k:v['ce'] for k,v in groups.items()}, ppl={k:v['ppl'] for k,v in groups.items()},
                  top1={k:v['accuracy'] for k,v in groups.items()},
                  v2_sources={k:v['ppl'] for k,v in v2.items() if k not in ('prose','exercises','all')})
    return result


def pair(rows):
    by_id = {(r['kind'], r['seed']): r for r in rows}
    if len(rows) != 6 or set(by_id) != {(k, seed) for k in s.A for seed in s.SEEDS}:
        raise ValueError('Incomplete paired seed cohort')
    deltas = []
    for seed in s.SEEDS:
        semi, control = (by_id[k,seed] for k in s.A)
        deltas.append(dict(seed=seed, **{k:semi['ce'][k]-control['ce'][k] for k in LOSSES}))
    average = {k:mean(d[k] for d in deltas) for k in LOSSES}
    direction = {k: s.A[0] if all(d[k]<0 for d in deltas) else
                 s.A[1] if all(d[k]>0 for d in deltas) else None for k in LOSSES}
    eligible = {k:all(all(by_id[k,i]['gates'].values()) for i in s.SEEDS) for k in s.A}
    stats = {}
    for kind in s.A:
        group = [by_id[kind,seed] for seed in s.SEEDS]
        stats[kind] = dict(ppl={k: math.exp(mean(r['ce'][k] for r in group)) for k in LOSSES},
                           swaps=[r['swaps']['both_correct'] for r in group],
                           qa=[r['qa']['whole_exact_hits'] for r in group],
                           exact_gain=mean(r['matched']['delta'] for r in group))
    return dict(eligible=eligible, rows=rows, stats=stats, paired_ce=deltas, mean_ce=average,
                direction=direction, relative_ppl={k:math.expm1(v) for k,v in average.items()})


def screen(rows):
    grid = {(r['bias'], r['smoothing']): r for r in rows}
    if (len(rows) != 4 or len({r['kind'] for r in rows}) != 1 or any(r['seed']!=101 for r in rows)
            or set(grid) != {(b,t) for b in s.readout.BIASES for t in s.readout.SMOOTHING}):
        raise ValueError('Incomplete readout grid')
    ref, smooth, frozen, both = (grid[b,t] for b in ('log1p_init','no_bias') for t in (0.,.03))
    effects = {}
    for key in LOSSES:
        a,b,c,d = (r['ce'][key] for r in (ref,smooth,frozen,both))
        effects[key] = dict(freeze=((c-a)+(d-b))/2, smooth=((b-a)+(d-c))/2,
                            interaction=(d-c)-(b-a))
    ranked = []
    for r in sorted(rows, key=lambda r:r['ce']['v1']):
        delta = {k:r['ce'][k]-ref['ce'][k] for k in LOSSES}
        flags = [k for k in ('prose','v2','v2_prose') if delta[k]>0]
        flags.extend(k for k in ('state_rank','gain8','prose_gain8') if r[k]<ref[k])
        ranked.append(dict(r, change=delta, worse=flags))
    return dict(rows=ranked, effects=effects)


def read_scores():
    s.validate_v2()
    s.health._inputs()
    records = []
    for cell in s.cells():
        row = json.loads(s.path(cell).read_text())
        s.validate(row, cell)
        _, rec = s.load(cell)
        if rec['sha256'] != row['sha256']:
            raise ValueError('Training checkpoint mismatch')
        extra = json.loads((ROOT/'answers'/s.path(cell).name).read_text())
        if (extra['sha256'] != row['sha256'] or
                extra['source'] != s.base.digest(Path(phase05_answers.__file__))):
            raise ValueError('Mismatched exercise loss split')
        records.append(dict(summarize(row), answers=extra['scores']))
    return records


def assemble():
    rows = read_scores()
    a = pair([r for r in rows if r['kind'] in s.A])
    b = {k:screen([r for r in rows if r['kind']==k]) for k in s.B}
    probe = json.loads((features.OUT/'results.json').read_text())
    f = probe['results']
    if (probe['inputs'] != features.inputs() or len(f) != 6
            or {(r['kind'],r['seed'],r['checkpoint_sha256']) for r in f} !=
               {(r['kind'],r['seed'],r['sha256']) for r in a['rows']}):
        raise ValueError('Unmatched feature checkpoints')
    a['features'] = {kind: {metric: mean(r[metric] for r in f if r['kind']==kind)
                            for metric in ('effective','selectivity','adjusted','imbalance')}
                     for kind in s.A}
    c = binding.assemble()
    if not c['complete'] or c != json.loads((binding.train.OUT/'results.json').read_text()):
        raise ValueError('Incomplete retrieval results or cached report out of date')
    compact = []
    for r in c['results']:
        end = r['final']
        compact.append(dict(kind=r['kind'], parameters=r['parameters'], half=r['half']['scenes'],
                            scenes=end['scenes'], correct=end['correct'], middle=end['middle']['count'],
                            both=end['actor_intervention']['correct_before_and_after']['count'],
                            four=end['scores']['4_brief']['scenes'], passed=r['binding_pass']))
    report = dict(A=a, B=b, C=dict(rows=compact, factorial=c['factorial']), sources=s.signature(),
                  training_targets=s.base.TARGETS, steps=s.base.STEPS, validation_only=True)
    json.dumps(report, allow_nan=False)
    return report


def table(lines, columns, rows):
    lines.extend(['| ' + ' | '.join(columns) + ' |', '|---|' + '---:|'*(len(columns)-1)])
    for row in rows:
        if len(row) != len(columns):
            raise ValueError('Wrong table width')
        lines.append('| ' + ' | '.join(map(str, row)) + ' |')
    lines.append('')


def cell_name(r):
    if r['kind'] in s.A:
        return f"{NAMES[r['kind']]} {r['seed']}"
    bias = 'zero' if r['bias']=='no_bias' else 'log'
    return f"{NAMES[r['kind']]} {bias} {r['smoothing']:.0%}"


def misses(r):
    return ', '.join(k for k,v in r['gates'].items() if not v) or 'Pass'


def markdown(data):
    a,b,c = (data[k] for k in 'ABC')
    ar = a['rows']
    br = [r for v in b.values() for r in v['rows']]
    direction = NAMES.get(a['direction']['prose'], 'No consistent winner')
    candidate = 'Semi is eligible for a matched v2 data pilot' if a['eligible'][s.A[0]] else 'Hold the v2 data pilot'
    lines = ['# Phase 0.5 · What can advance?', '',
             f'**{candidate}.** {direction} led on v1 prose in all three pairs.' if
             a['direction']['prose'] else f'**{candidate}.** The direction of the prose result varied by seed.',
             '', 'The three decisions are independent. Width scaling and 50M training remain on hold. '
             'All language models used 10,001,748 v1 targets, 8,102 updates, width 64, eight layers, '
             'four heads and 128 tokens of context. The v2 numbers measure transfer before any v2 training. '
             'All scores use validation data. No test split was evaluated.', '',
             '[Review brief](GEMINI_REVIEW.md) · [Interactive comparison](index.html) · [Fixed protocol](../../PHASE05.md) · '
             '[Computed results](results.json) · [Per-model measurements](scores/) · [Reproduction](REPRODUCE.md)',
             '', '## A · Semi-nonnegative language model versus Transformer', '',
             'Both models have 922,688 parameters. Semi uses ReLU and nonnegative MLP output weights '
             'with a signed attention and residual path. The Transformer uses GELU. The runs share '
             'the same token order across seeds. Seed 101 informed the revised attention rule. '
             'Seeds 202 and 303 are new checks. PPL is perplexity. Lower is better.', '']
    table(lines, ['Model and seed', 'v1 PPL', 'Prose', 'v2 PPL', 'v2 prose', 'Gate misses'],
          [[cell_name(r), *(f"{r['ppl'][k]:.3f}" for k in ('v1','prose','v2','v2_prose')), misses(r)]
           for r in ar])
    lines += ['Differences below are Semi minus Transformer in nats per token. Negative favors Semi. '
              'Mean perplexities are exp(mean loss), and relative changes are exp(mean difference) − 1.', '']
    ks = ('prose','v1','v2_prose','v2')
    table(lines, ['Pair', 'v1 prose', 'v1 overall', 'v2 prose', 'v2 overall'],
          [[d['seed'], *(f'{d[k]:+.5f}' for k in ks)] for d in a['paired_ce']] +
          [['Mean ΔCE', *(f"{a['mean_ce'][k]:+.5f}" for k in ks)],
           ['PPL change', *(f"{a['relative_ppl'][k]:+.2%}" for k in ks)]] +
          [[NAMES[k]+' PPL',*(f"{v['ppl'][m]:.3f}" for m in ks)] for k,v in a['stats'].items()])
    lines += ['### Where does the v2 result come from?', '',
              'Perplexity by source. Stories, dialogue and creative writing contribute to the prose figure. '
              'All other sources contribute to v2 exercises. The score includes prompts.', '']
    parts = ('stories', 'dialogue', 'creative', 'social', 'comprehension', 'grounded', 'math')
    table(lines, ['Model', *(key.capitalize() for key in parts)],
          [[cell_name(r), *(f"{r['v2_sources'][k]:.2f}" for k in parts)] for r in ar])
    lines += ['### Sparsity and intervention', '',
              'Effective units measure how many units contribute substantially per token and layer. '
              'Selectivity measures how much larger their contributions are on nouns in the target category. '
              'The adjusted effect measures extra loss from removing four selected final-layer units on '
              'target versus other nouns, after subtracting a matched removal control. Positive is more '
              'specific. The two architectural changes prevent attribution to either one alone.', '']
    table(lines, ['Three-seed mean','Effective units of 256','Selectivity','Adjusted effect (nats)','Energy mismatch'],
          [[NAMES[k],f"{v['effective']:.2f}",f"{v['selectivity']:+.4f}",f"{v['adjusted']:+.4f}",
            f"{v['imbalance']:.1%}"] for k,v in a['features'].items()])
    lines += ['[Layer firing rates, unit selection, held-out nouns and controls](features/README.md)', '',
              '## B · Readout and label smoothing', '',
              'Seed 101 only. Within each architecture, rows are ranked by v1 overall loss. '
              'Log denotes a trainable nonnegative bias initialized to log(1 + count). Zero denotes '
              'a bias frozen at zero. Percentages are training label smoothing. Validation uses ordinary '
              'cross-entropy with no smoothing or temperature fitting. v1 has 256,834 tokens, including '
              '102,573 prose and 154,261 exercise tokens. Rare means fewer than 500 training occurrences '
              'and covers 9,853 exercise targets. v2 has 218,669 tokens with 137,073 in prose.', '']
    table(lines, ['Configuration','v1 PPL','Prose','Exercises','Rare CE','v2 PPL','v2 prose','Gate misses'],
          [[cell_name(r),*(f"{r['ppl'][k]:.2f}" for k in ('v1','prose','exercises')),
            f"{r['ce']['rare']:.3f}",f"{r['ppl']['v2']:.2f}",f"{r['ppl']['v2_prose']:.2f}",misses(r)]
           for r in br])
    table(lines, ['Configuration','Bias min / max','Top-1 v1','Rare top-1','ΔCE v1','ΔCE v2','Regressions vs log 0%'],
          [[cell_name(r),' / '.join(f'{v:.3f}' for v in r['bias_range']),f"{r['top1']['v1']:.2%}",
            f"{r['top1']['rare']:.2%}",f"{r['change']['v1']:+.4f}",f"{r['change']['v2']:+.4f}",
            ', '.join(r['worse']) or '—'] for r in br])
    lines += ['Freezing averages zero minus log over both smoothing levels. Smoothing averages 3% minus 0% '
              'over both biases. Interaction is the smoothing effect with frozen zero minus that with log. '
              'Negative main effects reduce loss. These interventions also change the learned representations. '
              'The frozen comparison bundles initialization and trainability. A win needs replication.', '']
    table(lines, ['Effect in nats','v1','Prose','Exercises','Rare','Frequent','v2','v2 prose','v2 exercises'],
          [[NAMES[k]+' '+effect, *(f"{v['effects'][m][effect]:+.4f}" for m in LOSSES)]
           for k,v in b.items() for effect in ('freeze','smooth','interaction')])
    lines += ['[Readout training and verification](readout/README.md)', '',
              '## Which language checks failed?', '',
              'Language requires <55 overall and <30 prose PPL, also beating the bigram (69.73 and 42.36). '
              'Deep attention needs median VO rank >5 in layers 2–8 and replacement losses above +0.25 and '
              '+0.15 nats. Minimum rank is diagnostic under the revised rule. The original Phase 0 result '
              'stands. State and context need layer 8 rank >10, eight-token gain ≥0.020 overall and >0 in '
              'prose. The matched suffix probe has 45,429 positions, including 2,236 prose positions.', '']
    table(lines, ['Model','Median VO','Min VO','ΔCE 2–8','ΔCE 3–8','L8 rank','Top energy','Gain 8','Prose gain 8'],
          [[cell_name(r),f"{r['median_rank']:.2f}",f"{r['min_deep_vo_rank']:.2f}",
            f"{r['delta_ce']:+.4f}",f"{r['delta_ce_l3']:+.4f}",f"{r['state_rank']:.2f}",
            f"{r['state_top_energy']:.1%}",f"{r['gain8']:+.5f}",f"{r['prose_gain8']:+.5f}"] for r in ar+br])
    lines += ['### Can the model follow a changed passage?', '',
              'v1 compares intact and shuffled passages of matched length on 2,909 questions. '
              'A pass requires positive gains in both exact accuracy and log probability of the whole answer. '
              'The harder swap check counts pairs with both different answers generated correctly. '
              'v2 choice selects among family answers using likelihood. Exact requires greedy generation '
              'through the end token. A whole family requires every member correct. A fixed answer per family reaches '
              'at most 48.11% choice on individual questions and zero complete families.', '']
    table(lines, ['Model','Intact','Shuffled','Gain (pp)','Δ log p','Swaps /139','v2 choice /636',
                  'Families /306','v2 exact /636','Exact families /306'],
          [[cell_name(r),r['matched']['full_hits'],r['matched']['control_hits'],f"{100*r['matched']['delta']:+.2f}",
            f"{r['matched']['logp_gain']:+.3f}",r['swaps']['both_correct'],r['qa']['hits'],r['qa']['whole_hits'],
            r['qa']['exact_hits'],r['qa']['whole_exact_hits']] for r in ar+br])
    lines += ['### Supplementary check on answers versus prompts', '',
              'The v1 exercise loss includes 138,304 prompt tokens and 15,957 answer tokens across '
              '3,088 questions and 158 writing tasks. Prompts end at the A marker. Each answer includes '
              'its final punctuation and end token. The text column excludes the end token. '
              'v2 covers 41,884 prompt and 2,803 answer tokens on the same 636 social and comprehension '
              'questions as above. The v2 exercise column in the readout comparison also includes math '
              'and grounded text. These diagnostic splits do not affect the gates.', '']
    table(lines, ['Model','v1 prompt CE','Answer CE','Text CE','Text top-1','v2 prompt CE','Answer CE','Text CE','Text top-1'],
          [[cell_name(r), *(value for dataset in ('v1','v2')
             for value in [*(f"{r['answers'][dataset][key]['ce']:.3f}" for key in ('prompt','answer','text')),
                           f"{r['answers'][dataset]['text']['accuracy']:.2%}"])] for r in ar+br])
    lines += ['## C · Supervised retrieval', '',
              'These are separate models trained from scratch on 99,900 examples twice. Each scene requires '
              'all six answers for three owners in two clause orders. Only the final 3,122-step result counts. '
              'A pass requires 361 scenes out of 450. The Both column counts prompts correct before and after cycling '
              'the names in the facts. Four-owner scenes are an extrapolation check.', '']
    table(lines, ['Model','Parameters','Half /450','Final /450','Prompts /2700','Middle /900','Both /2700',
                  'Four /450','Gate'],
          [[NAMES[r['kind']],f"{r['parameters']:,}",r['half'],r['scenes'],r['correct'],r['middle'],r['both'],
            r['four'],'Pass' if r['passed'] else 'Fail'] for r in c['rows']])
    lines += ['All strict arms use density 0.05 with a shared bank of initial tensors. '
              'The hybrids tie Q/K only on the indicated heads. CP ties both paths. Asymmetric ties neither. '
              'Unshared factors start independently, so tying also changes initial similarity and model size. '
              'One seed and a separate 61-word task cannot establish language-model comprehension.', '',
              '[Binding methods, factorial effects and diagnostics](binding/README.md) · '
              '[Previous Phase 0 decision](../phase0/README.md)', '']
    return '\n'.join(lines)


def interactive(data):
    template = Path(__file__).with_name('phase05_view.html').read_text()
    if template.count('/*DATA*/') != 1:
        raise ValueError('Missing embedded data slot')
    payload = json.dumps(dict(data, names=NAMES), allow_nan=False, separators=(',',':'))
    return template.replace('/*DATA*/', payload.replace('<', r'\u003c'))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = assemble()
    report_text = markdown(result)
    s.p.write_json(ROOT/'results.json', result)
    (ROOT/'README.md').write_text(report_text)
    (ROOT/'index.html').write_text(interactive(result))
    print('Eligible for v2 pilot', result['A']['eligible'])
