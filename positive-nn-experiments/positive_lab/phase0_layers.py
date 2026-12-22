"""Layer-by-layer explanations on a fixed validation slice, independent of gates."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import phase0_train as train, phase0_health as health, progression as p
from .phase0_model import Phase0LM, KINDS

OUT = train.OUT/'layers'


def sample():
    # Fixed batches, stratified across the four lessons. Never choose by loss.
    return [row for i in range(1, 5) for row in p.dataset(i, 'val', 24)[:5]]


@torch.inference_mode()
def explain(net, batches):
    net.eval()
    depth, dim = len(net.layers), net.dim
    n = 0
    tensor = torch.zeros(depth, dim, dim, dtype=torch.float64)
    energy = torch.zeros(depth, dtype=torch.float64)
    total = torch.zeros(depth, dim, dtype=torch.float64)
    small, nll = torch.zeros(2, depth, dtype=torch.float64)
    self_sum, last_sum = torch.zeros(2, depth, net.heads, dtype=torch.float64)
    after_first = 0
    for x, y, _ in batches:
        valid = y != p.IGNORE
        target = y[valid]
        n += len(target)
        valid_past = valid[:, 1:]
        after_first += int(valid_past.sum())
        hidden, traces = net.encode(x)
        for i, (state, trace) in enumerate(zip(hidden, traces, strict=True)):
            h, a, delta, _, u, z = trace
            state = state[valid]
            logit = net.logits(state)
            if net.strict:
                if any(not torch.isfinite(t).all() or t.min() < 0 for t in (h,a,delta,state,u,z,logit)):
                    raise ArithmeticError('Positive activation constraint violation')
                torch.testing.assert_close(a.sum(-1), torch.ones_like(a[...,0]), atol=1.e-5, rtol=0)
                self_sum[i] += a.diagonal(dim1=-2, dim2=-1)[:, :, 1:].transpose(1, 2)[valid_past].double().sum(0)
                last_sum[i] += a.diagonal(offset=-1, dim1=-2, dim2=-1).transpose(1, 2)[valid_past].double().sum(0)
            elif net.kind == 'semi_nonnegative' and h.min() < 0:
                raise ArithmeticError('Negative semi-nonnegative hidden activation')
            delta = delta[valid].double()
            total[i] += delta.sum(0)
            energy[i] += delta.square().sum()
            state64 = state.double()
            tensor[i] += state64.T @ state64
            small[i] += (state64.abs() < .05).sum()
            nll[i] += F.cross_entropy(logit, target, reduction='none').double().sum()
    layers = []
    for i, layer in enumerate(net.layers):
        geom = health.geometry(tensor[i])
        fraction = float(total[i].square().sum() / (n*energy[i])) if energy[i] else None
        row = dict(layer=i+1, state_rank=geom['rank'], state_top_energy=geom['top_energy'],
                   vo_rank=health.vo_rank(layer), exit_ce=float(nll[i]/n),
                   below_005=float(small[i]/(n*dim)), attention_rms=math.sqrt(float(energy[i])/(n*dim)),
                   attention_mean_energy=fraction)
        if net.strict:
            row.update(att_gate=float(layer.att_gate.mean()), mlp_gate=float(layer.mlp_gate.mean()),
                       self_attention=(self_sum[i]/after_first).tolist(),
                       previous_attention=(last_sum[i]/after_first).tolist())
        layers.append(row)
    return dict(targets=n, after_first=after_first, layers=layers)


def measure(kind, seed, batches, final=False):
    base = train.OUT / f'{kind}_{seed}.pt'
    if final:
        net, rec = train.load(kind, seed)
        info = rec['history'][-1]
        source = rec['sha256']
    else:
        path = base.with_suffix('.resume.pt')
        # The training process atomically replaces this file on the next save.
        with path.open('rb') as f:
            payload = torch.load(f, map_location='cpu', weights_only=True)
            f.seek(0)
            import hashlib
            source = hashlib.file_digest(f, 'sha256').hexdigest()
        if payload['spec'] != train.specification(kind, seed):
            raise ValueError('Snapshot provenance mismatch')
        net = Phase0LM(kind, **train.SHAPE)
        net.load_state_dict(payload['weights'])
        train.validate(net)
        info = payload['history'][-1]
    result = dict(kind=kind, seed=seed, final=final, step=info['step'], targets_seen=info['targets'],
                  source=source, code=train.digest(Path(__file__)), **explain(net, batches))
    out = OUT / f"{kind}_{seed}_{info['step']}.json"
    p.write_json(out, result)
    print(kind, info['step'], 'rank', round(result['layers'][-1]['state_rank'], 2),
          'slice CE', round(result['layers'][-1]['exit_ce'], 3), flush=True)
    return result


def monitor(seed):
    OUT.mkdir(exist_ok=True, parents=True)
    batches = sample()
    seen = {}
    while len([v for v in seen.values() if v == train.STEPS]) < len(KINDS):
        for kind in KINDS:
            base = train.OUT / f'{kind}_{seed}.pt'
            if seen.get(kind) == train.STEPS:
                continue
            final = base.with_suffix('.json').exists()
            if not final:
                if not base.with_suffix('.resume.pt').exists():
                    continue
                step = json.loads(base.with_suffix('.progress').read_text())[-1]['step']
                if step//1000 <= seen.get(kind, 0)//1000:
                    continue
            try:
                r = measure(kind, seed, batches, final)
                seen[kind] = r['step']
            except FileNotFoundError:
                if final or not base.with_suffix('.json').exists():
                    raise
        if not all(seen.get(k) == train.STEPS for k in KINDS):
            time.sleep(12)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--monitor', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.monitor:
        monitor(args.seed)
    else:
        OUT.mkdir(exist_ok=True, parents=True)
        batches = sample()
        for k in KINDS:
            measure(k, args.seed, batches, final=True)
