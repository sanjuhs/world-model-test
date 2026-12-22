"""Replay signed ReLU binding checkpoints on the Track C validation scenes."""
import fcntl
import json
from pathlib import Path

import torch

from . import phase05_binding_report as scoring
from . import phase15_binding as train, phase15_binding_supplement as extra
from .progression import write_json

track, base, OUT = train.track, train.base, train.OUT


def evaluate(kind, rows):
    supplemental = kind == extra.KIND
    scores = []
    spec = None
    for step in (track.PASS, track.STEPS):
        net, rec, _ = extra.load(step) if supplemental else train.load(kind, step)
        if spec is not None and spec != rec['spec']:
            raise ValueError('Inconsistent checkpoint specification')
        spec = rec['spec']
        result = dict(kind=kind, step=step, checkpoint_sha256=rec['sha256'],
                      **scoring.evaluate(net, rows))
        scores.append(result)
        print(kind, step, result['scenes'], 'answers', result['correct'],
              'middle', result['middle']['count'],
              'both', result['actor_intervention']['correct_before_and_after']['count'],
              flush=True)
    half, final = scores
    return dict(kind=kind, seed=track.SEED, parameters=spec['parameters'], spec=spec,
                primary=final['primary'], binding_pass=final['primary'] > .8,
                half=half, final=final)


def assemble():
    rows = scoring.validation()
    primary = [evaluate(kind, rows) for kind in train.KINDS]
    other = []
    if extra.path(track.STEPS).with_suffix('.json').exists():
        other.append(evaluate(extra.KIND, rows))
    all_runs = primary + other
    specs = [r['spec'] for r in all_runs]
    for key in ('shape','steps','row_sha256','seed','bank_sha256','objective',
                'passes','batch','warmup','peak_lr','activation','self_visible'):
        if any(s[key] != specs[0][key] for s in specs):
            raise ValueError(f'Changed common setting {key}')
    if (specs[0]['initial_sha256'] != specs[1]['initial_sha256']
            or specs[0]['initial_sha256'] != specs[0]['bank_sha256']
            or any(s['parameters'] != specs[2]['parameters'] for s in specs[2:])):
        raise ValueError('Mismatched initialization or parameter budget')
    paths = (Path(__file__), Path(scoring.__file__), Path(scoring.errors.__file__))
    return dict(seed=track.SEED, split='val', complete=True, supplemental_complete=bool(other),
                evaluation_sources={p.name: base.digest(p) for p in paths},
                hashes={k: base.row_hash(v) for k, v in rows.items()},
                results=primary, supplemental=other)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = assemble()
        pt = OUT/'results.json'
        if pt.exists():
            old = json.loads(pt.read_text())
            if old['results'] != report['results'] or old['hashes'] != report['hashes']:
                raise ValueError('Primary validation replay mismatch')
            if old['supplemental'] and old['supplemental'] != report['supplemental']:
                raise ValueError('Supplemental validation replay mismatch')
        write_json(pt, report)
