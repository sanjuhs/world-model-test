"""Score the two fixed Track C checkpoints on validation scenes only."""
import argparse
import fcntl
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import phase05_binding as train, phase0_binding_errors as errors
from .progression import write_json

base = train.base


def validation():
    frames = {n: base.data.heldout(n, mixed=True, split='val') for n in (2, 3, 4)}
    rows = {f'{n}_{f}': frames[n][f] for n, f in
            ((2, 'brief'), (3, 'brief'), (3, 'full'), (4, 'brief'))}
    if any(len(r) != 450 * 2 * int(k[0]) for k, r in rows.items()):
        raise ValueError('Incomplete validation frames')
    rows['3_cycled'] = errors.cycle_owners(rows['3_brief'])
    return rows


def summarize(rows, logits, n):
    gold = torch.tensor([y for _, y in rows])
    hits = (logits.argmax(-1) == gold).reshape(-1, n*2)
    return dict(correct=int(hits.sum()), prompts=hits.numel(), scenes=int(hits.all(1).sum()),
                n_scenes=len(hits), ce=F.cross_entropy(logits.double(), gold).item())


@torch.inference_mode()
def evaluate(net, rows):
    scores, logits = {}, {}
    for key, examples in rows.items():
        score = torch.cat([base.predict(net, x, lengths)
                           for x, lengths, _ in base.pack(examples, 128)])
        if (score.shape != (len(examples), len(base.data.VOCAB))
                or not torch.isfinite(score).all() or (net.strict and score.min() < 0)):
            raise ValueError('Bad validation scores')
        logits[key] = score
        scores[key] = summarize(examples, score, int(key[0]))
    brief = scores['3_brief']
    stats = errors.contrasts(rows['3_brief'], logits['3_brief'])
    cycle = errors.intervention(rows['3_brief'], logits['3_brief'], rows['3_cycled'], logits['3_cycled'])
    if (brief['scenes'] != stats['scenes']['count'] or brief['correct'] != stats['prompts']['count']
            or scores['3_cycled']['scenes'] != cycle['scenes_after']['count']
            or stats['accuracy_by_target_slot'][1]['total'] != 900):
        raise ValueError('Inconsistent validation group counts')
    return dict(primary=brief['scenes']/brief['n_scenes'], scores=scores,
                middle=stats['accuracy_by_target_slot'][1], actor_intervention=cycle,
                diagnostics=stats, **brief)


def evaluate_checkpoint(kind, step, rows, recompute=False):
    net, rec, _ = train.load(kind, step)
    key = dict(kind=kind, step=step, checkpoint_sha256=rec['sha256'], split='val',
               evaluation_sources={p.name: base.digest(p) for p in
                                   (Path(__file__), Path(errors.__file__))},
               hashes={k: base.row_hash(v) for k, v in rows.items()})
    path = train.path(kind, step).with_suffix('.val.json')
    if path.exists() and not recompute:
        result = json.loads(path.read_text())
        if any(result[k] != v for k, v in key.items()):
            raise ValueError('Changed validation inputs, run with --recompute')
    else:
        result = dict(key, **evaluate(net, rows))
        write_json(path, result)
    brief = result['scores']['3_brief']
    if (result['primary'] != brief['scenes']/450 or brief['n_scenes'] != 450
            or brief['prompts'] != 2700 or any(brief[k] != result[k] for k in brief)):
        raise ValueError('Unexpected primary score')
    return rec['spec'], result


def factorial(rows):
    values = {r['kind']: r['primary'] for r in rows}
    if not {'nonneg_asym', 'nonneg_cp', 'qk_only', 'vo_only'} <= values.keys():
        return None
    a, b = values['nonneg_asym'], values['nonneg_cp']
    q, v = values['qk_only'], values['vo_only']
    return dict(qk_effect_vo_free=q-a, qk_effect_vo_tied=b-v, vo_effect_qk_free=v-a,
                vo_effect_qk_tied=b-q, interaction=b-v-q+a)


def assemble(recompute=False):
    rows = validation()
    results = []
    interim = []
    for kind in train.KINDS:
        if not train.path(kind, train.PASS).with_suffix('.json').exists():
            continue
        spec, half = evaluate_checkpoint(kind, train.PASS, rows, recompute)
        if not train.path(kind, train.STEPS).with_suffix('.json').exists():
            interim.append(dict(kind=kind, half=half))
            print(kind, 'half', half['scenes'], flush=True)
            continue
        spec2, final = evaluate_checkpoint(kind, train.STEPS, rows, recompute)
        if spec != spec2 or half['hashes'] != final['hashes']:
            raise ValueError('Half and final checkpoint mismatch')
        results.append(dict(kind=kind, seed=train.SEED, parameters=spec['parameters'], spec=spec,
                            primary=final['primary'], binding_pass=final['primary'] > .8,
                            evaluation_sources=final['evaluation_sources'], half=half, final=final))
        print(kind, half['scenes'], '->', final['scenes'], 'middle', final['middle']['count'],
              'both', final['actor_intervention']['correct_before_and_after']['count'], flush=True)
    if len({r['spec']['bank_sha256'] for r in results if r['spec']['strict']}) > 1:
        raise ValueError('Different strict initialization banks')
    return dict(seed=train.SEED, complete=len(results) == len(train.KINDS),
                results=results, interim=interim, factorial=factorial(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (train.OUT/'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = assemble(args.recompute)
        write_json(train.OUT/'results.json', report)
