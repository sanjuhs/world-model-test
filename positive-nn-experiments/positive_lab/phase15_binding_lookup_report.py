"""Replay the signed full-tie mixed-mask fit on the fixed validation tasks."""
import json
from pathlib import Path

import torch

from . import phase05_binding_report as scoring
from . import phase15_binding_attention as attention, phase15_binding_lookup as train
from .progression import write_json

base, track, OUT = train.base, train.track, train.OUT


def report():
    rows = scoring.validation()
    hashes = {k: base.row_hash(v) for k,v in rows.items()}
    ref_path = train.main.OUT/'results.json'
    ref = json.loads(ref_path.read_text())
    if hashes != ref['hashes']:
        raise ValueError('Changed validation prompts')
    first = ref['results'][0]['spec']
    scores, records = [], []
    for step in (track.PASS, track.STEPS):
        net, rec, _ = train.load(step)
        result = dict(step=step, checkpoint_sha256=rec['sha256'], **scoring.evaluate(net, rows))
        print(train.KIND, step, result['scenes'], result['correct'], result['middle'], flush=True)
        scores.append(result)
        records.append(rec)
    spec = records[1]['spec']
    if (records[0]['spec'] != spec
            or records[0]['history'] != records[1]['history'][:len(records[0]['history'])]):
        raise ValueError('Checkpoint history mismatch')
    for key in ('seed','shape','batch','steps','warmup','peak_lr','row_sha256',
                'bank_sha256','objective','weight_decay','gradient_norm_cap'):
        if spec[key] != first[key]:
            raise ValueError(f'Changed protocol {key}')
    measured = json.loads((OUT/'attention.json').read_text())
    lookup = measured['models'][train.KIND]
    if (measured['rows_sha256'] != hashes['3_brief']
            or measured['source_sha256'] != base.digest(Path(attention.__file__))
            or measured['reference_sha256'] != base.digest(ref_path)
            or lookup['checkpoint_sha256'] != records[1]['sha256']
            or lookup['correct'] != scores[1]['correct']):
        raise ValueError('Attention replay mismatch')
    sources = (Path(__file__), Path(scoring.__file__), Path(scoring.errors.__file__))
    return dict(kind=train.KIND, seed=track.SEED, split='val', complete=True, spec=spec,
                parameters=spec['parameters'], primary=scores[1]['primary'],
                binding_pass=scores[1]['scenes'] >= 361, half=scores[0], final=scores[1],
                hashes=hashes, evaluation_sources={p.name: base.digest(p) for p in sources},
                reference_sha256=base.digest(ref_path), attention_sha256=base.digest(OUT/'attention.json'))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    results = report()
    output = OUT/'results.json'
    if output.exists() and json.loads(output.read_text()) != results:
        raise ValueError('Saved replay differs')
    write_json(output, results)
