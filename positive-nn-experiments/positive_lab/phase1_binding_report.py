"""Replay the three fixed Track C references beside the two Phase 1 controls."""
import argparse
import fcntl
import json
from pathlib import Path

import torch

from . import phase05_binding_report as old
from . import phase1_binding as run
from .progression import write_json

OUT = run.OUT
KINDS = ('nonneg_asym', 'qk_init', 'qk_only', 'semi_nonnegative', 'semi_prompt')
NAMES = ('Separate starts', 'Equal starts, then separate', 'Permanent sharing',
         'Semi, answer only', 'Semi, answer + prompt')
LABEL = dict(zip(KINDS, NAMES))


def measure(kind, step, examples, recompute=False):
    reused = kind not in run.PARENTS
    loader = run.track.load if reused else run.load
    net, rec, _ = loader(kind, step)
    hashes = {name: run.base.row_hash(rows) for name, rows in examples.items()}
    methods = {p.name: run.base.digest(p) for p in
               (Path(__file__), Path(old.__file__), Path(old.errors.__file__))}
    key = dict(kind=kind, step=step, checkpoint_sha256=rec['sha256'], split='val',
               evaluation_sources=methods, hashes=hashes)
    cache = run.path(kind, step).with_suffix('.val.json')
    if cache.exists() and not recompute:
        result = json.loads(cache.read_text())
        if any(result[k] != v for k, v in key.items()):
            raise ValueError('Stale validation cache. Use --recompute')
    else:
        result = dict(key, **old.evaluate(net, examples))
    if reused:
        reference = run.reference_rows()[kind]
        archived = reference['half' if step == run.track.PASS else 'final']
        original = dict(result, evaluation_sources={k: v for k, v in methods.items()
                                                    if k != Path(__file__).name})
        if rec['spec'] != reference['spec'] or original != archived:
            raise ValueError(f'Track C replay failed for {kind} at {step}')
    if not cache.exists() or recompute:
        write_json(cache, result)
    return result, rec


def assemble(recompute=False):
    rows = old.validation()
    results, pending = [], []
    for kind in KINDS:
        reused = kind not in run.PARENTS
        if not reused and not run.path(kind, run.track.PASS).with_suffix('.json').exists():
            pending.append(dict(kind=kind))
            continue
        half, prior = measure(kind, run.track.PASS, rows, recompute)
        if not reused and not run.path(kind, run.track.STEPS).with_suffix('.json').exists():
            pending.append(dict(kind=kind, half=half))
            continue
        end, rec = measure(kind, run.track.STEPS, rows, recompute)
        if rec['spec'] != prior['spec'] or rec['history'][:len(prior['history'])] != prior['history']:
            raise ValueError('Checkpoints do not share one schedule')
        results.append(dict(kind=kind, reused=reused, spec=rec['spec'], half=half, final=end,
                            parameters=rec['spec'].get('reference_spec', rec['spec'])['parameters'],
                            primary=end['primary'], binding_pass=end['scenes'] >= 361,
                            qk_l2_deltas=rec.get('qk_l2_deltas'),
                            prompt_targets=rec.get('prompt_targets', 0)))
        print(kind, half['scenes'], '->', end['scenes'], 'correct', end['correct'],
              'changes', end['actor_intervention']['changed_answer']['count'], flush=True)
    return dict(seed=run.track.SEED, complete=not pending, pending=pending, results=results,
                reference_sha256=run.REF_HASH, steps=run.track.STEPS, prompt_weight=run.AUX)


def markdown(report):
    header = '# Phase 1 · Owner retrieval controls'
    if not report['complete']:
        return header + '\n\nWaiting for both checkpoints. See [progress](results.json).\n'
    rows = {r['kind']: r['final'] for r in report['results']}
    init, free, tied = (rows[k] for k in ('qk_init', 'nonneg_asym', 'qk_only'))
    semi, aux = (rows[k] for k in ('semi_nonnegative', 'semi_prompt'))
    lines = [
        header, '',
        'Seed 101, width 64, four heads, eight layers. The primary test requires all six '
        'answers in a three-owner scene, including the reversed clause order. A pass requires '
        'at least **361 of 450** validation scenes after 3,122 updates.', '',
        '## Results', '',
        '| Training choice | Half /450 | Final /450 | Answers /2700 | Middle /900 | '
        'Changed /2700 | Both /2700 | Four /450 | Gate |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in report['results']:
        f = r['final']
        c = f['actor_intervention']
        row = [LABEL[r['kind']], r['half']['scenes'], f['scenes'], f['correct'],
               f['middle']['count'], c['changed_answer']['count'],
               c['correct_before_and_after']['count'], f['scores']['4_brief']['scenes'],
               'Pass' if r['binding_pass'] else 'Fail']
        lines.append('| ' + ' | '.join(map(str, row)) + ' |')
    lines += [
        '', 'We cycle names in the facts while holding the question fixed. Every correct '
        'answer changes. “Changed” counts predictions that changed. “Both” requires the '
        'right answer before and after. Four owners exceed the training range.', '',
        '## What changed', '',
        f"**Strict attention.** Equal initialization solved {init['scenes']}/450 scenes, "
        f"a change of {init['scenes']-free['scenes']:+d} from independent starts. "
        f"Permanent sharing changed this by {tied['scenes']-init['scenes']:+d} scenes. "
        'Initial logits matched exactly for the latter two on the first training batch '
        'and a vocabulary sweep. The copied keys occupied separate storage and diverged '
        'from queries in all eight layers after one step. Both independent models have '
        '271,038 parameters. Sharing uses 238,270.', '',
        f"**Semi.** Adding prompt prediction changed scene count from {semi['scenes']} "
        f"to {aux['scenes']} and three-owner answer cross-entropy from {semi['ce']:.3f} "
        f"to {aux['ce']:.3f} nats. Both runs use the same RoPE model and initial weights. "
        'The new loss adds 0.25 times mean prompt next-token loss to mean answer loss. '
        'It scores 3,995,352 real prompt transitions over two passes, excluding padding '
        'and the final answer. The comparison tests that coefficient on one seed. '
        'It cannot establish a particular optimization mechanism.', '',
        '## Reproduction', '',
        'The three original rows were replayed from [Phase 0.5](../../phase05/binding/README.md). '
        'The two new runs use the same shuffled 99,900 examples twice, optimizer, schedule '
        'and validation scenes. These are supervised models trained separately from the language models.', '',
        'From `positive-nn-experiments` run', '',
        '```sh', 'export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
        '.venv/bin/python -B -m unittest positive_lab.test_phase1_binding',
        '.venv/bin/python -Bu -m positive_lab.phase1_binding qk_init',
        '.venv/bin/python -Bu -m positive_lab.phase1_binding semi_prompt',
        '.venv/bin/python -Bu -m positive_lab.phase1_binding_report --recompute', '```', '',
        '[Protocol](PROTOCOL.md) · [Metrics and hashes](results.json) · '
        '[Training](../../../phase1_binding.py) · [Scoring](../../../phase1_binding_report.py)', '',
    ]
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = assemble(args.recompute)
        write_json(OUT/'results.json', report)
        (OUT/'README.md').write_text(markdown(report))
