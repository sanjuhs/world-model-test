"""Reconstruct self-attention on all three-owner brief validation prompts."""
import argparse
import json
from pathlib import Path

import torch

from . import phase05_binding_report as scoring, phase15_binding as main
from . import phase15_binding_supplement as extra, phase15_binding_lookup as lookup
from .progression import write_json

base, track, OUT = main.base, main.track, lookup.OUT


def weights(layer, x):
    n, t, d = x.shape
    v = layer.norm1(x)

    def project(w):
        return (v @ w).view(n, t, layer.heads, d // layer.heads).transpose(1, 2)

    q, k = main.unit(project(layer.q)), main.unit(project(layer.keys()))
    a = (main.SCALE * (q @ k.transpose(-1, -2)) + layer.bias[:, :t, :t]).softmax(-1)
    update = (a @ project(layer.v)).transpose(1, 2).reshape(n, t, d) @ layer.o
    return a, update


@torch.inference_mode()
def measure(net, rows):
    layers, heads = len(net.layers), net.heads
    totals = torch.zeros(layers, heads, 5, dtype=torch.float64)
    err, tokens, correct = 0., 0, 0
    for ids, lengths, labels in base.pack(rows, 128):
        states, traces = net.encode(ids)
        x = net.embedding[ids]
        batch, last = torch.arange(len(ids)), lengths - 1
        pos = torch.arange(ids.shape[1])
        valid = (pos > 0) & (pos < lengths[:, None])
        tokens += int(valid.sum())
        prev = pos < last[:, None]
        owner = (ids == ids[batch, last, None]) & prev
        noun = (ids == labels[:, None]) & prev
        if not ((owner.sum(-1) == 1).all() and (noun.sum(-1) == 1).all()):
            raise ValueError('Expected one matching owner and one matching noun')
        for i, layer in enumerate(net.layers):
            a, update = weights(layer, x)
            actual = traces[i][2]
            torch.testing.assert_close(update, actual, atol=1e-4, rtol=1e-4)
            err = max(err, float((update-actual).abs().max()))
            self_w = a.diagonal(dim1=-2, dim2=-1)
            query = a[batch, :, last, :]
            totals[i,:,0] += (self_w * valid[:,None,:]).sum((0,2), dtype=torch.float64)
            totals[i,:,1] += self_w[batch, :, last].sum(0, dtype=torch.float64)
            totals[i,:,2] += (query * owner[:,None,:]).sum((0,2), dtype=torch.float64)
            totals[i,:,3] += (query * noun[:,None,:]).sum((0,2), dtype=torch.float64)
            totals[i,:,4] += (self_w[batch, :, last] > .5).sum(0)
            x = states[i]
        logits = net.logits(x[batch, last])
        correct += int((logits.argmax(-1) == labels).sum())

    def summarize(mask):
        slots = int(mask.sum())
        if slots < 1:
            raise ValueError('Empty attention group')
        token_n, query_n = slots*tokens, slots*len(rows)
        total = totals[mask].sum(0).tolist()
        return dict(head_layer_pairs=slots, noninitial_positions=token_n, queries=query_n,
                    mean_self=total[0]/token_n, query_self=total[1]/query_n,
                    query_owner=total[2]/query_n, query_noun=total[3]/query_n,
                    majority_self_queries=int(total[4]), majority_self_rate=total[4]/query_n)

    def group(i, j):
        layer = net.layers[i]
        if bool(torch.isneginf(layer.bias[j, 1, 1])):
            return 'tied_past'
        return 'tied' if j in layer.tied else 'free'

    groups, individual = {}, []
    for i in range(layers):
        for j in range(heads):
            name = group(i,j)
            single = torch.zeros(layers, heads, dtype=torch.bool)
            single[i,j] = True
            individual.append(dict(layer=i+1, head=j, group=name, **summarize(single)))
            if name not in groups:
                mask = torch.tensor([[group(a,b) == name for b in range(heads)]
                                     for a in range(layers)])
                groups[name] = dict(all_layers=summarize(mask))
                mask[:-1] = False
                groups[name]['final_layer'] = summarize(mask)
    return dict(groups=groups, by_head=individual, max_abs_update_error=err, correct=correct,
                prompts=len(rows), noninitial_tokens=tokens)


def collect(include_lookup):
    rows = scoring.validation()['3_brief']
    ref_file = main.OUT/'results.json'
    reference = json.loads(ref_file.read_text())
    row_hash = base.row_hash(rows)
    if row_hash != reference['hashes']['3_brief']:
        raise ValueError('Changed prompts')
    expected = {r['kind']: r['final'] for r in reference['results'] + reference['supplemental']}
    models = ['relu_cosine', 'relu_hybrid', extra.KIND]
    if include_lookup:
        models.append(lookup.KIND)
    output = {}
    for name in models:
        if name == lookup.KIND:
            net, rec, _ = lookup.load(track.STEPS)
        elif name == extra.KIND:
            net, rec, _ = extra.load(track.STEPS)
        else:
            net, rec, _ = main.load(name, track.STEPS)
        info = measure(net, rows)
        if name != lookup.KIND and (expected[name]['checkpoint_sha256'] != rec['sha256']
                                    or expected[name]['correct'] != info['correct']):
            raise ValueError('Prior model or accuracy mismatch')
        output[name] = dict(checkpoint_sha256=rec['sha256'], **info)
        print(name, {group: [round(piece['all_layers']['mean_self'],5),
                             round(piece['all_layers']['query_self'],5),
                             round(piece['final_layer']['query_self'],5)]
                     for group, piece in info['groups'].items()}, info['max_abs_update_error'], flush=True)
    return dict(models=output, steps=track.STEPS, seed=track.SEED, split='val',
                include_lookup=include_lookup, rows_sha256=row_hash,
                source_sha256=base.digest(Path(__file__)), reference_sha256=base.digest(ref_file))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-only', action='store_true')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = collect(not parser.parse_args().previous_only)
    filename = 'attention.json' if report['include_lookup'] else 'previous.json'
    if (OUT/'previous.json').exists():
        previous = json.loads((OUT/'previous.json').read_text())
        if any(report['models'][k] != v for k, v in previous['models'].items()):
            raise ValueError('Hybrid replay mismatch')
    write_json(OUT/filename, report)
