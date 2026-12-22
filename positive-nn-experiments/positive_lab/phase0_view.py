"""Bundle measured Phase 0 data into an offline, standalone comparison page."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'runs'/'phase0'
KINDS = ['nonneg_asym', 'nonneg_cp', 'true_transformer', 'semi_nonnegative']


def read(path):
    return json.loads(path.read_text())


def collect(seed, partial=False):
    results = read(OUT/'results.json') if (OUT/'results.json').exists() else {'decision':'pending', 'results':[]}
    binding = read(OUT.parent/'phase0_binding'/f'errors_{seed}.json')
    evidence = OUT.parent/'phase0_evidence'/'results.json'
    answers = read(evidence)['results'] if evidence.exists() else []
    old = OUT.parent/'phase0_legacy'/'results.json'
    archives = []
    if old.exists() and seed==101:
        for row in read(old)['results']:
            h = row['health']
            archives.append(dict(group=row['group'], model=row['model'], ppl=h['ppl'], rank=h['state_rank'],
                                 l2=h['delta_ce'], l3=h['delta_ce_l3'], gain=h['gain8']))
    calibration = OUT/'confidence'/'results.json'
    calibrated = []
    if calibration.exists() and read(calibration)['seed']==seed:
        for row in read(calibration)['results']:
            if row['model']!='bigram' and not any(r['lm_sha256']==row['checkpoint'] for r in results['results']):
                raise ValueError('Confidence scores on a different checkpoint')
            calibrated.append(dict(model=row['model'], temp=row['fit']['selected'], accuracy=row['raw']['all']['accuracy'],
                                   raw=row['raw']['all']['ppl'], adjusted=row['calibrated']['all']['ppl']))
    models = {}
    for kind in KINDS:
        entry = {}
        key = f'{kind}_{seed}'
        rows = sorted([read(p) for p in (OUT/'layers').glob(f'{key}_*.json')], key=lambda x:x['step'])
        entry['history'] = rows
        lm = next((r for r in results['results'] if r['kind']==kind and r['seed']==seed), None)
        errors = next((r for r in binding if r['kind']==kind and r['seed']==seed), None)
        qa = next((r for r in answers if r['kind']==kind and r['seed']==seed), None)
        effects = OUT/f'{key}.effects.json'
        if errors:
            entry['binding'] = errors
        if lm:
            entry.update(gates=lm['gates'], health=lm['health'], params=lm['parameters'])
            if not errors or errors['checkpoint_sha256'] != lm['retrieval']['sha256']:
                raise ValueError('Mismatched retrieval records')
            if qa:
                if qa['checkpoint_sha256'] != lm['lm_sha256']:
                    raise ValueError('Mismatched QA checkpoint')
                scores = qa['scores']
                entry['qa'] = dict(blank=scores['blank']['all'], matched=scores['shuffled']['all'],
                                   assignments=scores['assignments'])
            if effects.exists():
                effect = read(effects)
                if effect['checkpoint_sha256'] != lm['lm_sha256']:
                    raise ValueError('Mismatched effects checkpoint')
                entry['effects'] = effect
        if not partial:
            if not lm or not qa or not effects.exists() or not rows or not rows[-1]['final']:
                raise ValueError(f'Incomplete {kind}')
            if rows[-1]['source'] != lm['lm_sha256'] or rows[-1]['targets'] != effect['targets'][0]:
                raise ValueError('Inconsistent slice')
        models[kind] = entry
    return dict(seed=seed, decision=results['decision'], models=models, archived=archives, confidence=calibrated)


def build(seed, partial=False):
    payload = json.dumps(collect(seed, partial), allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    template = (ROOT/'phase0_view.html').read_text()
    target = OUT / ('preview.html' if partial else 'index.html')
    target.write_text(template.replace('/*DATA*/', payload))
    print(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--partial', action='store_true')
    build(**vars(parser.parse_args()))
