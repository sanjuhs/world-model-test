"""Frozen Phase 0 language diagnostics. Only training and validation v1 data enter here.

Rank is exp(entropy(normalized squared singular values)). Keep the common
direction in the state Gram matrix. Centering would remove the collapse being
tested. Validation means are never used for the intervention.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import islice
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from curriculum import loader
from . import context_check, final_exam as fe, long_context, progression

BATCH = 24
CAL_BATCHES = 8
CONTEXT = 128


def geometry(gram):
    """Rank and top energy of X given X.T @ X. A zero operator has rank 0."""
    e = torch.linalg.eigvalsh(gram.double()).clamp_min(0.)
    if not torch.isfinite(e).all():
        raise ArithmeticError('Nonfinite spectrum')
    if not e.sum():
        return dict(rank=0., top_energy=0.)
    p = e / e.sum()
    return dict(rank=float((-torch.xlogy(p, p).sum()).exp()), top_energy=float(p[-1]))


def vo_rank(layer):
    """Rank the effective map, including both factors of a tied value path."""
    if getattr(layer, 'vo', None) is not None:
        b = layer.vo.double()
        op = b @ b.T
    else:
        op = layer.v.double() @ layer.o.double()
    return geometry(op.T @ op)['rank']


def calibration_v1():
    for stage in fe.STAGES:
        batches = loader.batches(stage, 'train', batch_size=BATCH, context=CONTEXT)
        for x, y in islice(batches, CAL_BATCHES):
            yield torch.from_numpy(x), torch.from_numpy(y)


@torch.inference_mode()
def fit_means(net, calibration_batches):
    """One fixed vector per deep layer, averaged over scored training tokens."""
    net.eval()
    sums = {i: torch.zeros(net.dim, dtype=torch.float64) for i in range(1, len(net.layers))}
    n = 0
    for x, y, *_ in calibration_batches:
        valid = y != loader.IGNORE
        _, traces = net.encode(x)
        for i in sums:
            sums[i] += traces[i][2][valid].double().sum(0)
        n += int(valid.sum())
    if not n:
        raise ValueError('No calibration targets')
    return {i: (s / n).float() for i, s in sums.items()}, n


def gates(health):
    """LM checks only. The caller separately verifies binding and run eligibility."""
    return dict(
        perplexity=(health['ppl'] < min(55., health['bigram_ppl'])
                    and health['prose_ppl'] < min(30., health['bigram_prose_ppl'])),
        deep_attention=(health['min_deep_vo_rank'] > 5. and health['delta_ce'] > .15),
        context=(health['state_rank'] > 10. and health['gain8'] >= .020
                 and health['prose_gain8'] > 0.),
    )


def _inputs():
    root = loader.DATA
    manifest = json.loads((root / 'manifest.json').read_text())
    names = ['tokenizer.json'] + [f'{split}_{i}.{ext}' for split in ('train', 'val')
                                  for i in fe.STAGES for ext in ('bin', 'jsonl')]
    for name in names:
        if fe.sha(root / name) != manifest['sha256'][name]:
            raise ValueError(f'v1 data changed: {name}')
    sources = [Path(__file__)] + [Path(m.__file__) for m in (
        loader, progression, fe, context_check, long_context)]
    return dict(manifest_sha256=fe.sha(root / 'manifest.json'),
                source_sha256={p.name: fe.sha(p) for p in sources},
                torch=str(torch.__version__), numpy=np.__version__,
                calibration_batches_per_stage=CAL_BATCHES, batch=BATCH, context=CONTEXT,
                unigram_alpha=fe.ALPHA, bigram_prior_mass=fe.PRIOR)


@lru_cache(maxsize=1)
def _reference(manifest_sha256):
    """Share the same verified inputs across models scored in one process."""
    manifest = json.loads((loader.DATA / 'manifest.json').read_text())
    if fe.sha(loader.DATA / 'manifest.json') != manifest_sha256:
        raise ValueError('v1 manifest changed during scoring')
    train = (pair for stage in fe.STAGES for pair in
             loader.batches(stage, 'train', batch_size=256, context=CONTEXT))
    counts = fe.Counts(train)
    if counts.tokens != manifest['totals']['train']['tokens']:
        raise ValueError('Missing training targets')
    batches = [b for stage in fe.STAGES for b in progression.dataset(stage, 'val', BATCH)]
    baseline = fe.score_stage(batches, counts=counts, conditional=True)
    probe, suffixes = long_context.suffix_probe(context_check.validation(), 8)
    control = long_context.suffix_control(
        probe, suffixes, np.fromfile(loader.DATA / 'train_1.bin', dtype='<u2'))
    if (control['gain'] != 0. or probe.metadata['total'] != manifest['totals']['val']['tokens']
            or baseline['all']['tokens'] != probe.metadata['total']):
        raise ValueError('Invalid suffix control or incomplete validation')
    return batches, baseline, probe, control


@torch.inference_mode()
def evaluate(net, calibration_batches, validation_batches, *, baseline, probe, also_l3=False):
    """Score matched tokens with clean and mean-replaced attention. CPU float32."""
    if len(net.layers) < (3 if also_l3 else 2):
        raise ValueError('Missing deep layers')
    net.eval()
    means, cal_n = fit_means(net, calibration_batches)
    interventions = {'delta_ce': means}
    if also_l3:
        interventions['delta_ce_l3'] = {i: mean for i, mean in means.items() if i >= 2}
    sums = {k: 0. for k in interventions}
    gram = torch.zeros(net.dim, net.dim, dtype=torch.float64)
    n = prose = 0
    nll = prose_nll = 0.
    for x, y, lm in validation_batches:
        valid = y != loader.IGNORE
        gold = y[valid]
        state = net.encode(x)[0][-1][valid]
        z = state.double()
        gram += z.T @ z
        loss = F.cross_entropy(net.logits(state), gold, reduction='none').double()
        if lm.dtype != torch.bool or lm.shape != loss.shape:
            raise ValueError('Invalid prose mask')
        nll += float(loss.sum())
        prose_nll += float(loss[lm].sum())
        n += len(gold)
        prose += int(lm.sum())
        for k, constants in interventions.items():
            ablated = net.encode(x, means=constants)[0][-1][valid]
            sums[k] += float(F.cross_entropy(net.logits(ablated), gold, reduction='none').double().sum())
    if (not prose or n != baseline['all']['tokens'] or prose != baseline['prose']['tokens']
            or n != probe.metadata['total']):
        raise ValueError('Missing or mismatched validation targets')
    if not all(map(math.isfinite, (nll, prose_nll, *sums.values()))):
        raise ArithmeticError('Nonfinite validation loss')
    vo = [vo_rank(layer) for layer in net.layers]
    state_geometry = geometry(gram)
    suffix = context_check.evaluate(net, probe)
    result = dict(
        targets=n, prose_targets=prose, calibration_targets=cal_n,
        ce=nll/n, prose_ce=prose_nll/prose, ppl=math.exp(nll/n), prose_ppl=math.exp(prose_nll/prose),
        bigram_ppl=baseline['all']['ppl'], bigram_prose_ppl=baseline['prose']['ppl'],
        vo_ranks=vo, min_deep_vo_rank=min(vo[1:]),
        state_rank=state_geometry['rank'], state_top_energy=state_geometry['top_energy'],
        gain8=suffix['total']['gain'], prose_gain8=suffix['by_mode']['lm']['gain'],
        suffix8=dict(metadata=probe.metadata, **suffix),
        **{k: (value-nll)/n for k, value in sums.items()})
    result['gates'] = gates(result)
    return result


def evaluate_v1(net, *, also_l3=False):
    """Use the official previous-token predictor and all four validation stages."""
    inputs = _inputs()
    batches, baseline, probe, control = _reference(inputs['manifest_sha256'])
    health = evaluate(net, calibration_v1(), batches, baseline=baseline, probe=probe, also_l3=also_l3)
    health['suffix8']['control'] = control
    health['inputs'] = inputs
    return health
