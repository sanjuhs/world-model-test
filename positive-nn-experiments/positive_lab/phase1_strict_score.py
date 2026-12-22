"""Validate the isolated Q=K LM and compare it to the corresponding asymmetric run."""
from pathlib import Path
from statistics import median
from itertools import combinations
import json
import torch

from . import phase1_strict as exp
from . import phase05_score as score
from .phase0_train import digest
from .progression import write_json

OUT = exp.OUT
BASE = exp.REFERENCE[0]
TIED = exp.KIND


def inputs():
    return dict(source_sha256={**score.signature(), Path(__file__).name: digest(Path(__file__)),
                               'PHASE1.md': digest(score.p.ROOT/'PHASE1.md'),
                               Path(exp.__file__).name: digest(Path(exp.__file__))},
                reference_weight_sha256=digest(score.checkpoint(exp.REFERENCE)),
                reference_scores_sha256=digest(score.path(exp.REFERENCE)),
                strict_weight_sha256=digest(OUT/f'{exp.NAME}.pt'),
                training_record_sha256=digest(OUT/f'{exp.NAME}.json'),
                train_v1_sha256=score.base.MANIFEST, validation_v2_sha256=score.V2_SHA)


def reference():
    row = json.loads(score.path(exp.REFERENCE).read_text())
    score.validate(row, exp.REFERENCE)
    if row['sha256'] != exp.REFERENCE_SHA:
        raise ValueError('Changed comparison checkpoint')
    return row


def both_correct(families):
    """Count all unordered passage pairs with both answers generated exactly."""
    hits = total = 0
    for family in families:
        if len(set(family['answers'])) != len(family['exact']):
            raise ValueError('Expected distinct answers within each family')
        for left, right in combinations(family['exact'], 2):
            total += 1
            hits += int(left and right)
    return dict(n=total, hits=hits)


@torch.inference_mode()
def paired_validation(net, row):
    _, (families, jobs) = score.prepared_v2()
    details = score.qa.family_scores(families, score.qa.predictions(net, jobs))
    if score.qa.summarize(details) != row['v2']['qa']:
        raise ValueError('Recomputed QA results disagree')
    pairs = both_correct(details)
    if pairs['n'] != 366:
        raise ValueError('Incomplete v2 changed-answer pairs')
    return pairs


@torch.inference_mode()
def evaluate(net, rec):
    before = {k: v.clone() for k, v in net.state_dict().items()}
    h = score.health.evaluate_v1(net, also_l3=True)
    print('L8 effective rank', h['state_rank'], 'v1 PPL', h['ppl'], 'prose', h['prose_ppl'], flush=True)
    v1 = score.breakdown(net, h['ce'])
    v2 = score.transfer(net)
    passage = score.evidence.evaluate(net, score.prepared_v1())
    if any(not torch.equal(v, before[k]) for k, v in net.state_dict().items()):
        raise ValueError('Validation changed weights')
    spec = rec['spec']
    return dict(kind=net.kind, seed=spec['seed'], bias=spec['bias'], smoothing=spec['smoothing'],
                parameters=rec['parameters'], training_targets=rec['history'][-1]['targets'],
                steps=rec['history'][-1]['step'], sha256=rec['sha256'], sources=score.signature(),
                manifest=[score.base.MANIFEST, score.V2_SHA], bias_range=rec['bias_range'],
                logit_scale=18*float(net.temperature), health=h, v1=v1, v2=v2, passage=passage,
                gates=score.gates(h, passage['shuffled']['all']))


def check(row, kind):
    h, matched = row['health'], row['passage']['shuffled']['all']
    qa = row['v2']['qa']['all']
    expected = exp.REFERENCE_SHA if kind == BASE else digest(OUT/f'{exp.NAME}.pt')
    if ((row['kind'], row['seed'], row['bias'], row['smoothing']) != (kind, *exp.REFERENCE[1:])
            or row['sha256'] != expected or row['v2']['pairs']['n'] != 366
            or row['training_targets'] != score.base.TARGETS or row['steps'] != score.base.STEPS
            or row['sources'] != score.signature() or row['manifest'] != [score.base.MANIFEST, score.V2_SHA]
            or row['gates'] != score.gates(h, matched)
            or h['targets'] != 256834 or h['suffix8']['control']['gain'] != 0.
            or abs(row['v1']['all']['ce'] - h['ce']) > 1.e-6
            or abs(row['v1']['prose']['ce'] - h['prose_ce']) > 1.e-6
            or matched['n'] != 2909 or row['passage']['assignments']['n'] != 139
            or row['v2']['language']['all']['tokens'] != 218669
            or (qa['n'], qa['groups']) != (636, 306)):
        raise ValueError('Incomplete or mismatched validation')


def compare(a, b):
    check(a, BASE)
    check(b, TIED)
    if a['parameters'] - b['parameters'] != 8*64*64:
        raise ValueError('Unexpected parameter difference')
    pairs = {}
    for version, left, right in [('v1', a['v1'], b['v1']),
                                 ('v2', a['v2']['language'], b['v2']['language'])]:
        for group, r in left.items():
            if r['tokens'] != right[group]['tokens']:
                raise ValueError('Different validation denominators')
            pairs[f'{version}_{group}'] = {
                k: right[group][k]-r[k] for k in ('ce', 'ppl', 'accuracy')}
    return dict(direction='nonneg_qk minus nonneg_asym', language=pairs,
                health={k:b['health'][k]-a['health'][k] for k in (
                    'state_rank','state_top_energy','delta_ce','delta_ce_l3','gain8','prose_gain8')},
                v1_pair_hits=b['passage']['assignments']['both_correct']-a['passage']['assignments']['both_correct'],
                v2_pair_hits=b['v2']['pairs']['hits']-a['v2']['pairs']['hits'],
                v2_family_hits=b['v2']['qa']['all']['whole_exact_hits']-a['v2']['qa']['all']['whole_exact_hits'],
                dual_prototype_triggered=b['health']['state_rank'] < 10.)


def markdown(data):
    rows = [data[BASE], data[TIED]]
    change = data['comparison']
    delta = change['language']['v1_prose']['ppl']
    rank = rows[1]['health']['state_rank']
    lines = ['# Does sharing query and key weights help a strictly nonnegative language model?', '',
             f'At seed 101, tying Q to K changed v1 prose perplexity by {delta:+.2f} and '
             f'left layer-eight effective rank at {rank:.2f}/64. '
             'This single paired run is an exploratory comparison.', '',
             'Both models saw the same 10,001,748 v1 targets in 8,102 updates. They share width 64, '
             'eight layers, four heads, 128-token windows, a trainable log-count bias and 3% training '
             'label smoothing. The two initializations are identical outside K. Sharing Q and K removes '
             '32,768 parameters. Each layer retains independent V and O matrices with the original '
             '0.04 initialization density and direct output orientation. All losses below use ordinary '
             'cross-entropy. Both validation sets were kept out of training.', '',
             '## Language', '',
             'Lower perplexity is better. Each row pools the indicated targets across all four validation stages.', '',
             '| Validation subset | Targets | Asymmetric | Q=K | Change in nats per target |',
             '|---|---:|---:|---:|---:|']
    for version, groups in [('v1', ('all', 'prose', 'exercises', 'rare')),
                            ('v2', ('all', 'prose', 'exercises'))]:
        for group in groups:
            a, b = [(r['v1'] if version == 'v1' else r['v2']['language'])[group] for r in rows]
            label = 'rare exercise tokens' if group == 'rare' else group
            lines.append(f"| {version} {label} | {a['tokens']:,} | {a['ppl']:.2f} | {b['ppl']:.2f} "
                         f"| {b['ce']-a['ce']:+.4f} |")
    lines += ['', 'Rare tokens occur fewer than 500 times in v1 training. The v2 scores measure transfer to '
              'unseen material. Compare models within each row because the two corpora differ.', '',
              '## Context and attention', '',
              '| Model | L8 rank | L8 top energy | Median VO rank L2–8 | ΔCE L2–8 | ΔCE L3–8 | 8-token gain | Prose gain |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        h = r['health']
        lines.append(f"| {r['kind']} | {h['state_rank']:.2f} | {h['state_top_energy']:.1%} "
                     f"| {median(h['vo_ranks'][1:]):.2f} | {h['delta_ce']:+.4f} | {h['delta_ce_l3']:+.4f} "
                     f"| {h['gain8']:+.5f} | {h['prose_gain8']:+.5f} |")
    lines += ['', 'Positive ΔCE means replacing attention updates with fixed training means worsened '
              'validation loss. Positive gain means earlier context helped when the last eight tokens '
              'matched. Of 2,236 matched prose positions, only 125 had different prefixes.', '',
              '## Passage use and answer changes', '',
              '| Model | v1 exact with passage | v1 shuffled | Log probability gain | Both exact | Both preferred |',
              '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        m, a = r['passage']['shuffled']['all'], r['passage']['assignments']
        lines.append(f"| {r['kind']} | {m['full_exact']:.2%} | {m['control_exact']:.2%} | {m['logp_gain']:+.4f} "
                     f"| {a['both_correct']}/{a['n']} | {a['both_preferred']}/{a['n']} |")
    lines += ['', 'The first two columns compare the same 2,909 questions with intact and length-matched '
              'shuffled passages. The final columns require both assignments of each changed-answer pair.', '',
              '| Model | v2 choices | v2 free answers | Whole families by choice | Whole families by generation | Both generated per pair |',
              '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        q = r['v2']['qa']['all']
        pairs = r['v2']['pairs']
        lines.append(f"| {r['kind']} | {q['hits']}/{q['n']} | {q['exact_hits']}/{q['n']} "
                     f"| {q['whole_hits']}/{q['groups']} | {q['whole_exact_hits']}/{q['groups']} "
                     f"| {pairs['hits']}/{pairs['n']} |")
    lines += ['', 'A family passes only when every changed passage receives its own correct answer. '
              'The 366 unordered pairs include six pairs per four-way family and share passages. '
              'These are language-model scores. The supervised owner-retrieval task uses separate weights.', '',
              '## Phase 0.5 language checks', '',
              '| Model | Language | Deep attention | State and context | Passage effect |', '|---|---|---|---|---|']
    for r in rows:
        flags = ['Pass' if r['gates'][k] else 'Fail' for k in ('language','attention','context','passage')]
        lines.append('| ' + ' | '.join([r['kind'], *flags]) + ' |')
    lines += ['', 'The layer-eight rank '
              + ('remains below 10.' if change['dual_prototype_triggered'] else 'reached at least 10.'),
              'New residual designs are deferred under the [Phase 1 protocol](../../../PHASE1.md). '
              'One seed cannot establish a general effect of tying or a limit on positive residual streams.', '',
              '[Full results](results.json) · [Training record](nonneg_qk_101.json) · '
              '[Checks and thresholds](../../../PHASE05.md) · [Training code](../../../phase1_strict.py) · '
              '[Scoring code](../../../phase1_strict_score.py)', '',
              'Reproduce from `positive-nn-experiments` with the archived Phase 0.5 reference in place.', '',
              '    .venv/bin/python -B -m unittest positive_lab.test_phase1_strict',
              '    .venv/bin/python -Bu -m positive_lab.phase1_strict',
              '    .venv/bin/python -Bu -m positive_lab.phase1_strict_score', '']
    return '\n'.join(lines)


def run():
    score.health._inputs()
    score.validate_v2()
    net, rec = exp.load()
    a, fingerprint = reference(), inputs()
    b = evaluate(net, rec)
    a['v2']['pairs'] = paired_validation(exp.readout.load(*exp.REFERENCE)[0], a)
    b['v2']['pairs'] = paired_validation(net, b)
    data = {BASE:a, TIED:b, 'inputs':fingerprint, 'comparison':compare(a, b)}
    if inputs() != fingerprint or b['sha256'] != digest(OUT/f'{exp.NAME}.pt'):
        raise ValueError('Validation input changed during scoring')
    write_json(OUT/'results.json', data)
    (OUT/'README.md').write_text(markdown(data))
    print(json.dumps(data['comparison'], indent=2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run()
