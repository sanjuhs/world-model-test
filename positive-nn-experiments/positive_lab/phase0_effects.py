"""Localize attention utility by replacing one update at a time. Secondary only."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from . import phase0_health as health, phase0_layers as layers, phase0_train as train


@torch.inference_mode()
def replace_one(net, batches):
    net.eval()
    sums = torch.zeros(len(net.layers), net.dim, dtype=torch.float64)
    n = 0
    for x, y in health.calibration_v1():
        valid = y != train.loader.IGNORE
        traces = net.encode(x)[1]
        for i, trace in enumerate(traces):
            sums[i] += trace[2][valid].double().sum(0)
        n += int(valid.sum())
    means = (sums/n).float()
    losses = torch.zeros(len(means)+1, 2, dtype=torch.float64)
    counts = torch.zeros(2, dtype=torch.int64)
    for x, y, prose in batches:
        valid = y != train.loader.IGNORE
        gold = y[valid]
        counts[0] += len(gold)
        counts[1] += int(prose.sum())
        for j, patch in enumerate([{}] + [{i: m} for i, m in enumerate(means)]):
            states = net.encode(x, means=patch)[0]
            logits = net.logits(states[-1][valid])
            loss = F.cross_entropy(logits, gold, reduction='none').double()
            losses[j, 0] += loss.sum()
            losses[j, 1] += loss[prose].sum()
    ce = losses / counts
    if not torch.isfinite(ce).all():
        raise ValueError('Invalid ablation score')
    delta = ce[1:] - ce[0]
    return dict(targets=counts.tolist(), calibration_targets=n, ce=ce[0].tolist(),
                delta_ce=delta[:, 0].tolist(), prose_delta_ce=delta[:, 1].tolist())


def run(seed, kinds):
    batches = layers.sample()
    for kind in kinds:
        net, rec = train.load(kind, seed)
        effects = dict(kind=kind, seed=seed, code=train.digest(Path(__file__)),
                       checkpoint_sha256=rec['sha256'], **replace_one(net, batches))
        print(kind, effects['delta_ce'], flush=True)
        train.p.write_json(train.OUT / f'{kind}_{seed}.effects.json', effects)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--kinds', nargs='+', choices=train.KINDS, default=train.KINDS)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
