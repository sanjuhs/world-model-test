"""Secondary diagnostic for high validation loss. Gate scores stay uncalibrated."""
import argparse
import json
from pathlib import Path

import torch

from . import calibration as cal, phase0_train as train

OUT = train.OUT/'confidence'


def measure(seed, kinds):
    OUT.mkdir(exist_ok=True, parents=True)
    path = train.p.DATA/'manifest.json'
    if train.digest(path) != train.MANIFEST:
        raise ValueError('Unexpected corpus')
    manifest = json.loads(path.read_text())
    context = cal.inputs(manifest, train.MANIFEST)
    context['split'], halves = cal.validation(manifest)
    context['source_sha256']['phase0_confidence.py'] = train.digest(Path(__file__))
    rows = []
    for kind in ['bigram', *kinds]:
        name = 'bigram' if kind=='bigram' else f'{kind}_{seed}'
        cache = OUT / f'{name}.json'
        net, rec = (None, None) if kind=='bigram' else train.load(kind, seed)
        key = cal.sha(json.dumps([context, kind, rec and rec['sha256']], sort_keys=True))
        if cache.exists() and (saved := json.loads(cache.read_text()))['key'] == key:
            result = saved['result']
        else:
            scores = cal.measure(halves, net=net, counts=cal.frequencies(manifest) if net is None else None)
            result = dict(model=kind, checkpoint=rec and rec['sha256'], **scores)
            train.p.write_json(cache, dict(key=key, result=result))
        if (result['unchanged_top1'] != context['split']['score']['tokens'] or
                result['fit']['tokens'] != context['split']['fit']['tokens']):
            raise ValueError('Incomplete scoring or fitting split')
        print(kind, result['fit']['selected'], result['raw']['all']['ppl'],
              result['calibrated']['all']['ppl'], flush=True)
        rows.append(result)
    if set(kinds) != set(train.KINDS):
        return
    train.p.write_json(OUT/'results.json', dict(seed=seed, inputs=context, results=rows))
    lines = ['# Is confidence part of the language gap?', '',
             f"Seed {seed}. Choose one temperature per frozen model on 128,931 validation targets. "
             'Score the other 127,903 validation targets after freezing this choice. '
             'The split groups related records and follows the [existing protocol](../../../CALIBRATION.md). '
             'Temperatures above one soften the probabilities. Every top prediction stayed identical. '
             'These are secondary scores on a subset and cannot change the full-validation gates.', '',
             '| Model | Temperature | Overall PPL | Prose PPL | Exercise PPL | Overall top 1 | Mean confidence |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        raw, adj = r['raw'], r['calibrated']
        fields = [r['model'], str(r['fit']['selected'])]
        fields += [f"{raw[m]['ppl']:.2f} → {adj[m]['ppl']:.2f}" for m in ('all', 'prose', 'exercises')]
        fields += [f"{raw['all']['accuracy']:.2%}",
                   f"{raw['all']['mean_confidence']:.2%} → {adj['all']['mean_confidence']:.2%}"]
        lines.append('| '+' | '.join(fields)+' |')
    lines += ['', 'Arrows compare raw and calibrated predictions. A remaining deficit after calibration '
              'means this single global temperature was insufficient to close it. The exercise score '
              'includes prompts. [Scores and hashes](results.json)', '']
    (OUT/'README.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--kinds', nargs='*', choices=train.KINDS, default=train.KINDS)
    torch.set_num_threads(1)
    measure(**vars(parser.parse_args()))
