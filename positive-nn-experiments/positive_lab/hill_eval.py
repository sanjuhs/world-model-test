"""Frozen, validation-only comparison for the Hill activation experiment.

Run .venv/bin/python -B -m positive_lab.hill_eval --run after all nine new
checkpoints have completed. No optimizer or training data are used here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import tokenizers
import torch

from curriculum import loader
from . import final_exam as fe, progression as p, qa_exam as qa

OUT = p.RUNS / 'hill_eval'
SEEDS = (101, 202, 303)
NEW = ('hill_C', 'linear_C', 'hill_A')
ARMS = (*NEW, 'signed', 'A', 'B', 'C', 'tied_B')
COMPARISONS = (('hill_C', 'C'), ('hill_C', 'linear_C'), ('hill_C', 'tied_B'),
               ('hill_C', 'signed'), ('hill_A', 'A'))
ACTIVE = 1e-6
LOW_SD = 1e-5
MIN_REDUCTION = 0.05


def tag(arm):
    return 'hill64' if arm in NEW else 'tied64' if arm == 'tied_B' else 'growing64'


def required():
    """Reject a partial cohort before loading data or scoring any model."""
    paths = {(arm, seed): p.RUNS/tag(arm)/f'{arm}_{seed}_s4.pt' for arm in ARMS for seed in SEEDS}
    missing = [path.stem for path in paths.values()
               if not path.is_file() or not path.with_suffix('.json').is_file()]
    if missing:
        raise fe.Locked('Waiting for final checkpoints and reports. ' + ', '.join(missing))
    return paths


def inputs(manifest, signature):
    files = ['tokenizer.json'] + [f'val_{s}.{ext}' for s in fe.STAGES for ext in ('bin', 'jsonl')]
    data = {f: fe.sha(loader.DATA/f) for f in files}
    if any(value != manifest['sha256'][key] for key, value in data.items()):
        raise ValueError('Validation corpus hash mismatch')
    src = [Path(__file__), p.ROOT/'network.py', p.ROOT/'hill_lm.py', p.ROOT/'tied_lm.py',
           p.ROOT/'tied_primary.py', p.ROOT/'HILL.md']
    src.extend(Path(m.__file__) for m in (p, fe, qa, qa.examiner, qa.social_exam, qa.build, loader))
    return dict(split='val', manifest_sha256=signature, data_sha256=data,
                source_sha256={f.name:fe.sha(f) for f in src}, torch=str(torch.__version__),
                numpy=np.__version__, tokenizers=tokenizers.__version__,
                lm_batch=fe.BATCH, qa_batch=qa.BATCH, active=ACTIVE, low_sd=LOW_SD)


def validate_state(net, positive):
    if any(m.training for m in net.modules()):
        raise RuntimeError('All layers must be in evaluation mode')
    if any(not torch.isfinite(x).all() for x in net.state_dict().values()):
        raise ArithmeticError('Nonfinite checkpoint value')
    if not torch.all(net.gain == 1):
        raise ValueError('Incomplete depth transition')
    if positive and (any(param.min() < 0 for param in net.parameters())
                     or any(block.threshold.min() < 0 for block in net.layers)):
        raise ArithmeticError('Negative parameter or threshold in a nonnegative model')


def load_hill(path, arm, seed, manifest, context):
    from .hill_lm import ARMS as configured, HillLM
    if set(configured) != set(NEW):
        raise fe.Locked('Hill arm list differs from the fixed comparison')
    blob = path.read_bytes()
    signature = hashlib.sha256(blob).hexdigest()
    records = {}
    for stage in fe.STAGES:
        meta = path.with_name(f'{arm}_{seed}_s{stage}.json')
        raw = meta.read_bytes()
        records[meta.name] = hashlib.sha256(raw).hexdigest()
        check_replay(meta, signature if stage == 4 else fe.sha(meta.with_suffix('.pt')), records)
        r = json.loads(raw)
        cfg = r['settings']
        targets = manifest['parts'][f'train_{stage}']['tokens']
        if (r['kind'], r['seed'], r['stage'], r['width'], r['depth']) != (arm, seed, stage, 64, 2*stage):
            raise fe.Locked(f'Wrong model identity in {meta.name}')
        if (cfg['limit'] is not None or cfg['tag'] != 'hill64' or cfg['width'] != 64
                or cfg['fixed_depth'] != 0 or cfg['final_only'] or cfg['batch'] != fe.BATCH
                or r['targets'] != targets or r['history'][-1]['tokens'] != targets
                or r['steps'] != r['history'][-1]['step']
                or r['validation']['targets'] != manifest['parts'][f'val_{stage}']['tokens']
                or r['sha256']['manifest.json'] != context['manifest_sha256']):
            raise fe.Locked(f'Incomplete or incompatible stage in {meta.name}')
        for name in ('network.py','progression.py','hill_lm.py'):
            if name in r['sha256'] and r['sha256'][name] != context['source_sha256'][name]:
                raise fe.Locked(f'Source hash differs in {meta.name} for {name}')
    sources = path.parent / 'sources.json'
    if sources.is_file():
        recorded = json.loads(sources.read_text())
        for name in ('hill_lm.py','HILL.md','tied_primary.py','network.py','progression.py'):
            if recorded.get(name) != context['source_sha256'][name]:
                raise fe.Locked(f'{name} changed since training')
        records[sources.name] = fe.sha(sources)
    saved = torch.load(io.BytesIO(blob), map_location='cpu', weights_only=True)
    if any(saved[k] != r[k] for k in ('kind', 'seed', 'stage', 'width', 'depth')):
        raise fe.Locked(f'Checkpoint and report disagree in {path.name}')
    net = HillLM(arm, r['width'], r['depth']).eval()
    net.load_state_dict(saved['weights'], strict=True)
    if sum(param.numel() for param in net.parameters()) != r['parameters']:
        raise fe.Locked(f'Parameter count differs in {path.name}')
    return net, dict(group='hill64', model=arm, seed=seed, width=64, depth=8,
                     parameters=r['parameters'], final_only=False, fixed_depth=0,
                     checkpoint_sha256=signature, stage_sha256=records)


def check_replay(meta, signature, records):
    replay = meta.parent/'checks'/meta.name
    if not replay.is_file():
        raise fe.Locked(f'Waiting for forward replay record {meta.name}')
    raw = replay.read_bytes()
    audit = json.loads(raw)
    if audit.get('checkpoint') != signature or audit.get('record') != records[meta.name]:
        raise fe.Locked(f'Forward replay hashes differ for {meta.name}')
    records['checks/' + replay.name] = hashlib.sha256(raw).hexdigest()


def cohort(paths, manifest, context):
    models = []
    for (arm, seed), path in paths.items():
        if arm in NEW:
            net, meta = load_hill(path, arm, seed, manifest, context)
        else:
            net, meta = fe.complete(path, manifest, context['manifest_sha256'], primary=arm != 'tied_B')
        if (meta['model'], meta['seed'], meta['width'], meta['depth'], meta['parameters'],
            meta['final_only'], meta['fixed_depth']) != (arm, seed, 64, 8, 788481, False, 0):
            raise fe.Locked(f'Unexpected checkpoint settings in {path.name}')
        validate_state(net, arm != 'signed')
        reports = [json.loads(path.with_name(f'{arm}_{seed}_s{s}.json').read_text()) for s in fe.STAGES]
        meta['recorded_stage4_ce'] = reports[-1]['validation']['layers'][-1]['ce']
        meta['training_seconds'] = sum(r['elapsed'] for r in reports)
        models.append((net, meta))
    return models


@contextmanager
def frozen(net):
    """Check every parameter and buffer, including thresholds and calibration flags."""
    before = {k:v.detach().clone() for k,v in net.state_dict().items()}
    try:
        yield
    finally:
        after = net.state_dict()
        changed = [k for k in before if k not in after or not torch.equal(before[k], after[k])]
        if changed or set(after) != set(before):
            raise RuntimeError(f'Checkpoint changed during evaluation. {changed}')
        if any(m.training for m in net.modules()):
            raise RuntimeError('Evaluation mode changed during scoring')


@torch.inference_mode()
def activity(net, batches):
    """Post-activation feedforward values on valid positions in lesson four."""
    stats = [torch.zeros((3, layer.up.shape[1]), dtype=torch.float64) for layer in net.layers]
    n = 0
    for x, y, _ in batches:
        valid = y != loader.IGNORE
        n += int(valid.sum())
        _, traces = net.encode(x)
        for moments, trace in zip(stats, traces, strict=True):
            h = trace[0][valid].double()
            if not torch.isfinite(h).all() or (h < 0).any():
                raise ArithmeticError('Invalid post-activation value')
            moments[0] += h.sum(0)
            moments[1] += h.square().sum(0)
            moments[2] += (h > ACTIVE).sum(0)
    if not n:
        raise ValueError('No active validation positions')
    layers = []
    for i, (total, square, fires) in enumerate(stats, 1):
        sd = (square/n - (total/n).square()).clamp_min(0).sqrt()
        layers.append(dict(layer=i, units=len(sd), silent=int((fires == 0).sum()),
                           low_sd=int((sd < LOW_SD).sum()), median_sd=float(sd.median()),
                           firing_rate=float(fires.mean()/n)))
    totals = {key:sum(layer[key] for layer in layers) for key in ('units','silent','low_sd')}
    return dict(positions=n, layers=layers, **totals)


@torch.inference_mode()
def measure(net, batches, rows, prepared):
    if any(r['split'] != 'val' or r['mode'] != 'qa' for r in rows):
        raise ValueError('Expected validation QA only')
    with frozen(net):
        lm = fe.evaluate(batches, net=net)
        hidden = activity(net, batches[4])
        if hidden['positions'] != lm['stages']['4']['all']['tokens']:
            raise ArithmeticError('Stage-four activity and language target counts disagree')
        hits = qa.predict(net, prepared)
        scores = qa.summarize(rows, hits)
    return dict(language=lm, qa=scores, activity=hidden, frozen=True)


def cached(context, meta, compute):
    key = hashlib.sha256(json.dumps([context, meta], sort_keys=True).encode()).hexdigest()
    path = OUT/'cache'/f"{meta['model']}_{meta['seed']}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['key'] == key:
            return saved['scores']
    scores = compute()
    path.parent.mkdir(exist_ok=True, parents=True)
    p.write_json(path, dict(key=key, scores=scores))
    return scores


def fields(scores):
    lm, q, a = scores['language'], scores['qa']['all'], scores['activity']
    return dict(all_ppl=lm['aggregate']['all']['ppl'], prose_ppl=lm['aggregate']['prose']['ppl'],
                exercise_ppl=lm['aggregate']['exercises']['ppl'], stage4_ce=lm['stages']['4']['all']['ce'],
                stage4_ppl=lm['stages']['4']['all']['ppl'], exact=q['exact'], group_exact=q['group_exact'],
                silent=a['silent']/a['units'], low_sd=a['low_sd']/a['units'])


def aggregate(records):
    by = {(r['model']['model'], r['model']['seed']):fields(r['scores']) for r in records}
    if len(records) != len(by) or set(by) != {(k,s) for k in ARMS for s in SEEDS}:
        raise ValueError('A complete matched cohort is required')
    means = {arm:{k:mean(by[arm,s][k] for s in SEEDS) for k in by[arm,SEEDS[0]]} for arm in ARMS}
    comparisons = []
    for arm, reference in COMPARISONS:
        delta = {str(s):by[arm,s]['stage4_ce']-by[reference,s]['stage4_ce'] for s in SEEDS}
        comparisons.append(dict(arm=arm, reference=reference, by_seed=delta, mean=mean(delta.values()),
                                lower=sum(v<0 for v in delta.values()), tied=sum(v==0 for v in delta.values()),
                                higher=sum(v>0 for v in delta.values())))
    return means, comparisons


def decision(comparisons):
    primary = next(r for r in comparisons if (r['arm'],r['reference']) == ('hill_C','C'))
    return dict(comparison='hill_C minus C', required_reduction=MIN_REDUCTION,
                mean_delta=primary['mean'], lower_seeds=primary['lower'],
                met=primary['lower']==len(SEEDS) and primary['mean'] <= -MIN_REDUCTION)


def markdown(report):
    records = report['checkpoints']
    first = records[0]['scores']
    counts = first['language']['aggregate']
    q = first['qa']['all']
    primary = report['primary']
    verdict = 'meets' if primary['met'] else 'does not meet'
    lines = ['# Hill activation comparison on validation data', '',
             f"**Hill C {verdict} the [practical improvement criterion](../../HILL.md).** "
             f"Fourth-stage loss was lower than C on {primary['lower_seeds']} of 3 seeds. "
             f"The mean difference was {primary['mean_delta']:+.6f} nats per token. "
             'The protocol requires lower loss on all three seeds and a mean reduction of at least 0.05.', '',
             f"All {len(records)} frozen eight-layer models saw the same {counts['all']['tokens']:,} "
             f"validation targets across four lessons, including {counts['prose']['tokens']:,} in passages "
             f"and {counts['exercises']['tokens']:,} in exercises. Exact answers cover {q['n']:,} short "
             f"questions. Each of {q['groups']} matched groups requires every answer to be correct.", '',
             '## Fourth-stage cross-entropy differences', '',
             'Each cell is the first model’s cross-entropy minus the reference model’s on the same seed, '
             'in nats per token. Negative values favor the first model. Positive values favor the reference. '
             'Three paired runs give a descriptive comparison with no significance claim.', '',
             '| Model | Reference | 101 | 202 | 303 | Mean | Lower / equal / higher |',
             '|---|---|---:|---:|---:|---:|---:|']
    for c in report['comparisons']:
        diff = ' | '.join(f"{c['by_seed'][str(s)]:+.6f}" for s in SEEDS)
        lines.append(f"| {c['arm']} | {c['reference']} | {diff} | {c['mean']:+.6f} | "
                     f"{c['lower']} / {c['tied']} / {c['higher']} |")
    lines += ['', '## Means across three seeds', '',
              'Lower perplexity (PPL) is better. Within a run, losses are pooled by token count before '
              'exponentiation. This table averages the three per-run values. The exercise column includes '
              'the complete prompts and answers for both short questions and writing.', '',
              '| Model | All PPL | Prose PPL | Exercise PPL | Stage 4 PPL | Exact | Whole groups | Silent | Low SD |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm, m in report['means'].items():
        values = [f"{m[k]:.3f}" for k in ('all_ppl','prose_ppl','exercise_ppl','stage4_ppl')]
        values += [f"{m[k]:.2%}" for k in ('exact','group_exact','silent','low_sd')]
        lines.append('| ' + ' | '.join([arm, *values]) + ' |')
    lines += ['', '## Individual checkpoints', '',
              '| Model | Seed | All PPL | Prose PPL | Exercise PPL | Stage 4 CE | Stage 4 PPL | Exact hits | Whole groups | Silent | Low SD | Units | Training min |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        meta, scores = r['model'], r['scores']
        s, a, exact = fields(scores), scores['activity'], scores['qa']['all']
        lines.append(f"| {meta['model']} | {meta['seed']} | {s['all_ppl']:.3f} | {s['prose_ppl']:.3f} | "
                     f"{s['exercise_ppl']:.3f} | {s['stage4_ce']:.6f} | {s['stage4_ppl']:.3f} | "
                     f"{exact['hits']} | {exact['group_hits']} | {a['silent']} | {a['low_sd']} | "
                     f"{a['units']} | {meta['training_seconds']/60:.1f} |")
    replay = max(abs(fields(r['scores'])['stage4_ce']-r['model']['recorded_stage4_ce']) for r in records)
    lines += ['', '## Interpretation', '',
              'The final model exit supplies all scores. Exact match checks every greedy token including '
              'punctuation and EOS over the full vocabulary. A correct paraphrase can fail this test. '
              'Existing social templates admit shortcuts, so a correct group alone cannot establish reasoning.', '',
              'Activity uses only scored fourth-stage positions, excluding padding and repeated context. '
              'A silent feedforward unit never exceeds 0.000001. Low SD means population standard deviation '
              'below 0.00001. The counts can overlap. A positive activation may stay almost constant, '
              'and scales differ between model families. Activity alone cannot establish interpretability.', '',
              'Training minutes sum the recorded elapsed times of four local stages. Thread counts and '
              'concurrent jobs may differ, limiting speed comparisons.', '',
              f'All parameters and saved buffers, including thresholds, were checked for equality before '
              f'and after scoring. The largest absolute difference between recomputed fourth-stage loss '
              f'and the stored training report was {replay:.3g} nats per token.', '',
              '[Full results and hashes](summary.json) · [Evaluator](../../hill_eval.py)', '']
    return '\n'.join(lines)


def evaluate():
    paths = required()
    manifest_path = loader.DATA / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    context = inputs(manifest, fe.sha(manifest_path))
    # Load and validate all nine new finals and every comparison first.
    models = cohort(paths, manifest, context)
    batches = {stage:p.dataset(stage,'val',fe.BATCH) for stage in fe.STAGES}
    rows = list(qa.records('val',manifest))
    prepared = qa.prepare(rows)
    records = []
    for net, meta in models:
        scores = cached(context, meta, lambda: measure(net, batches, rows, prepared))
        for stage, scores_at_stage in scores['language']['stages'].items():
            if scores_at_stage['all']['tokens'] != manifest['parts'][f'val_{stage}']['tokens']:
                raise ValueError('Validation target count mismatch')
        if not scores['frozen'] or scores['qa']['all']['n'] != len(rows):
            raise ValueError('Invalid validation record')
        records.append(dict(model=meta, scores=scores))
        print(meta['model'], meta['seed'], 'validation complete', flush=True)
    means, comparisons = aggregate(records)
    report = dict(inputs=context, checkpoints=records, means=means, comparisons=comparisons,
                  primary=decision(comparisons))
    p.write_json(OUT/'summary.json', report)
    tmp = OUT/'README.pending'
    tmp.write_text(markdown(report), encoding='utf8')
    tmp.replace(OUT/'README.md')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    try:
        with (OUT/'.run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            evaluate()
    except BlockingIOError:
        parser.exit(2, 'Another Hill validation process is running.\n')
    except fe.Locked as error:
        parser.exit(2, f'Hill validation locked. {error}\n')


if __name__=='__main__':
    main()
