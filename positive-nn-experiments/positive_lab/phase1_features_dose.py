"""Post hoc within-prefix sensitivity. Uses the frozen primary audit's units unchanged."""
import argparse
import json
from pathlib import Path
from statistics import mean
import time

import torch

from . import phase1_features as main, phase1_features_data as data
from . import phase1_features_core as core, phase1_train as train
from .progression import write_json

OUT = data.OUT
DEPTHS = core.DEPTHS[:-1]


def pair_masks(saved, width):
    masks = torch.zeros(len(DEPTHS), 2, 8, 2, width)
    for d, record in enumerate(saved['v2']['layers'][:-1]):
        if record['depth'] != DEPTHS[d] or len(record['masks']) != 16:
            raise ValueError('Unexpected layer')
        for i, r in enumerate(record['masks']):
            if r['fold'] != i//8 or r['category'] != list(data.GROUPS)[i%8]:
                raise ValueError('Unexpected mask ordering')
            for arm, field in enumerate(('selected', 'control')):
                masks[d, i//8, i%8, arm, r[field]] = 1.
    if (masks.sum(-1) != 4.).any() or (masks.sum(-2) > 1).any():
        raise ValueError('Expected four disjoint units per arm')
    return masks


def equalize(h, masks, down):
    """Match net vector lengths per prefix. A silent arm forces both changes to zero."""
    changes = (h[:, None, None] * masks) @ down
    norm = torch.linalg.vector_norm(changes.double(), dim=-1)
    common = norm.amin(-1, keepdim=True)
    scales = torch.where(norm > 0., common / norm, 0.).float()
    if (scales > 1.).any():
        raise ArithmeticError('Unexpected amplification')
    return masks * scales.unsqueeze(-1), common.square(), norm.square().mean(-1, keepdim=True)


@torch.inference_mode()
def evaluate(net, masks, validation, lex):
    ids = torch.tensor(lex['ids'])
    summaries, words = [], []
    for x, col, word in core.batches(validation, 48):
        traces = net.encode(x)[1]
        adjusted, common, before = [], [], []
        for d, layer in enumerate(DEPTHS):
            h = traces[layer-1][0][torch.arange(len(x)), col]
            mask, joint, total = equalize(h, masks[d, word % 2], net.layers[layer-1].down)
            adjusted.append(mask.flatten(1, 2))
            common.append(joint)
            before.append(total)
        common = torch.stack(common, 1)
        before = torch.stack(before, 1)
        _, changed, energy, _ = core.edited_states(net, x, col, torch.stack(adjusted), DEPTHS)
        energy = energy.reshape(len(x), len(DEPTHS), 8, 2)
        torch.testing.assert_close(energy[..., 0], energy[..., 1], atol=1.e-7, rtol=5.e-6)
        scores = core.scores(net, changed.reshape(len(x), len(DEPTHS), 8, 2, -1), ids, word)
        benefit = scores[..., 1, :] - scores[..., 0, :]
        benefit.masked_fill_(common == 0, 0.)
        summaries.append(torch.cat([benefit, common, before, (common > 0).double()], -1))
        words.append(word)
    means = core.old.noun_means(torch.cat(summaries), torch.cat(words), range(64))
    groups = []
    for i, name in enumerate(lex['classes']):
        ce, mass, joint, total, overlap = means[i*8:(i+1)*8, :, i].mean((0, 1)).tolist()
        groups.append(dict(category=name, ce=ce, mass_pp=mass, energy=joint,
                           original_energy=total, overlap=overlap))
    overall = {key: mean(g[key] for g in groups) for key in groups[0] if key != 'category'}
    overall['fraction_retained'] = overall['energy']/overall['original_energy']
    return dict(**overall, groups=groups)


def report():
    records = [json.loads((OUT / f'dose_{a}_{seed}.json').read_text()) for a, seed in main.CELLS]
    lines = ['# Secondary check with equal perturbation lengths on each prefix', '',
             'This check was added after seeing that matching training energy left differences '
             'on held-out words. It uses the same v2 validation prefixes and unchanged four-unit '
             'masks from the [primary probe](README.md). It covers layers 2 through 7.', '',
             'At each prediction position the two edits are the selected and control residual '
             'vectors. Scale the longer edit down to the shorter length before downstream replay. '
             'If either is zero, keep both outcomes identical. No label, loss or model output '
             'chooses a scale. Each pair of applied edits is checked numerically.', '',
             'Positive values mean the selected edit hurt prediction more than the equally sized '
             'control. CE is in nats. Mass is in percentage points. Overlap counts the fraction '
             'of target examples with two nonzero edits. Retained energy divides the common '
             'squared length by the original average squared length after macro-averaging. '
             'Low overlap or low retained energy limits the size of effects this check can detect. '
             'This check removes differences in edit size that may themselves be useful selectivity.', '',
             '| Model | Seed | CE | Mass | Overlap | Retained energy |',
             '|---|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['kind']} | {r['seed']} | {r['ce']:+.5f} | {r['mass_pp']:+.4f} "
                     f"| {r['overlap']:.1%} | {r['fraction_retained']:.1%} |")
    lines += ['', '[Per-category results](dose.json) · [Replay code](../../../phase1_features_dose.py)', '']
    write_json(OUT/'dose.json', dict(records=records))
    (OUT/'DOSE.md').write_text('\n'.join(lines))


def run(seed):
    _, val, meta = data.dataset()
    for kind in train.KINDS:
        path = OUT / f'{kind}_{seed}.json'
        while not path.is_file():
            time.sleep(5)
        saved = json.loads(path.read_text())
        net, rec = train.load(kind, seed)
        if rec['sha256'] != saved['identity']['checkpoint_sha256'] or saved['v2']['counts'] != meta['validation']['docs_by_word']:
            raise ValueError('Unmatched checkpoint or sample')
        mask = pair_masks(saved, net.layers[0].down.shape[0])
        result = evaluate(net, mask, val, meta['lexicon'])
        write_json(OUT / f'dose_{kind}_{seed}.json', dict(seed=seed, kind=kind,
                   checkpoint=rec['sha256'], primary=data.sha(path), code=data.sha(Path(__file__)), **result))
        print(kind, seed, result['ce'], result['mass_pp'], result['fraction_retained'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed', type=int, choices=train.SEEDS)
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.seed is None:
        report()
    else:
        run(args.seed)
