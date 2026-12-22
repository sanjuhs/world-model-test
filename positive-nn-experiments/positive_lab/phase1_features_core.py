"""Causal single-position interventions. Earlier tokens retain their original keys and values."""
from __future__ import annotations

from statistics import mean

import torch
from torch.nn import functional as F

from . import phase05_features as old
from .phase0_model import rotate

VARIANTS = 3  # full selected, full control, attenuated stronger set
DEPTHS = (2, 3, 4, 5, 6, 7, 8)


def batches(rows, size=32):
    for start in range(0, len(rows), size):
        x, word = zip(*rows[start:start+size])
        yield (torch.nn.utils.rnn.pad_sequence([torch.as_tensor(r) for r in x], batch_first=True),
               torch.tensor([len(r)-1 for r in x]), torch.tensor(word))


def calibrate(h, down, selected, control):
    """Return the strong set to attenuate and the factor matching expected perturbation energy."""
    energies = [float((h[:, units].double() @ down[units].double()).square().sum(-1).mean())
                for units in (selected, control)]
    strong = int(energies[1] > energies[0])
    scale = (min(energies)/max(energies))**.5 if max(energies) else 1.
    return dict(energy=energies, strong=strong, scale=scale)


def lens(net, down, units, ids, tokenizer):
    scores = (down[units].sum(0) * net.norm.weight) @ net.read
    order = scores.argsort(descending=True, stable=True)
    ranks = order.argsort()[ids] + 1
    return dict(top_tokens=[tokenizer.decode([i]) for i in order[:10].tolist()],
                category_ranks=ranks.tolist(), top20_hits=int((ranks <= 20).sum()))


def choose(net, rows, lex, tokenizer, depths=DEPTHS):
    """Produce all mask choices without receiving any validation examples."""
    gold, hidden = [], []
    for x, col, word in batches(rows, size=48):
        traces = net.encode(x)[1]
        gold.append(word)
        hidden.append(torch.stack([traces[d-1][0][torch.arange(len(x)), col] for d in depths]))
    hidden, gold = torch.cat(hidden, 1), torch.cat(gold)
    length, _, dim = hidden.shape
    fractions = hidden.new_zeros((length, 2, 8, VARIANTS, dim))
    records = []
    for l, depth in enumerate(depths):
        down = net.layers[depth-1].down
        a = old.magnitudes(hidden[l], down)
        layer = []
        for fold in range(2):
            fit, _ = old.split(range(64), fold)
            aligned = hidden[l][gold % 2 != fold]
            for c, name in enumerate(lex['classes']):
                r = old.masks(a, gold, fit, c)
                r.update(fold=fold, category=name,
                         **calibrate(aligned, down, r['selected'], r['control']))
                group = lex['ids'][8*c:8*c+8]
                for k, arm in enumerate(('selected', 'control')):
                    fractions[l, fold, c, k, r[arm]] = 1.
                    r[arm+'_lens'] = lens(net, down, r[arm], group, tokenizer)
                fractions[l, fold, c, 2] = fractions[l, fold, c, r['strong']] * r['scale']
                layer.append(r)
        records.append(layer)
    return fractions, records


def propagate(block, clean, altered, col, cos, sin):
    """Evaluate independent edits of one position against its strictly earlier clean prefix."""
    batch, _, dim = clean.shape
    heads = block.heads
    size = dim // heads

    def split(z):
        return z.reshape(batch, -1, heads, size).transpose(1, 2)

    prior = block.norm1(clean)
    k = rotate(split(prior @ block.k), cos, sin)
    v = split(prior @ block.v)
    current = block.norm1(altered)
    angles = (cos[col, None, None], sin[col, None, None])
    query = rotate(split(current @ block.q), *angles)
    own_key = rotate(split(current @ block.k), *angles)
    own_value = split(current @ block.v)
    prior_score = query @ k.transpose(-2, -1)
    excluded = torch.arange(clean.size(1))[None, :] >= col[:, None]
    prior_score.masked_fill_(excluded[:, None, None, :], -torch.inf)
    own_score = (query * own_key).sum(-1, keepdim=True)
    prob = (torch.cat((prior_score, own_score), -1) * size**-.5).softmax(-1)
    mixed = prob[:, :, :, :-1] @ v + prob[:, :, :, -1:] * own_value
    u = altered + mixed.transpose(1, 2).reshape_as(altered) @ block.o
    z = block.norm2(u) @ block.up
    h = F.gelu(z) if block.kind == 'true_transformer' else F.relu(z)
    return u + h @ block.down


def edited_states(net, x, col, subsets, depths=DEPTHS):
    """Append one layer's independent interventions at each step of a single replay."""
    states, traces = net.encode(x)
    point = (torch.arange(len(x)), col)
    altered, changes, activations = None, [], []
    for i in range(depths[0]-1, len(net.layers)):
        block = net.layers[i]
        if altered is not None:
            altered = propagate(block, states[i-1], altered, col, net.pos0[:x.size(1)], net.pos1[:x.size(1)])
        if i+1 not in depths:
            continue
        h = traces[i][0][point]
        activations.append(h)
        change = (h[:, None] * subsets[len(changes)]) @ block.down
        changes.append(change.square().sum(-1))
        new = states[i][point][:, None] - change
        altered = new if altered is None else torch.cat([altered, new], 1)
    return states[-1][point], altered, torch.stack(changes, 1), torch.stack(activations, 1)


def verify(net, x, col, masks, depths):
    clean, variants, _, _ = edited_states(net, x, col, masks, depths)
    point = (torch.arange(len(x)), col)
    torch.testing.assert_close(clean, net.encode(x)[0][-1][point], atol=1.e-6, rtol=1.e-6)
    max_error = 0.
    for j, d in enumerate(depths):
        def edit(module, args, output):
            state, trace = output
            edited = state.clone()
            edited[point] = trace[4][point] + (trace[0][point] * (1.-masks[j, :, 0])) @ module.down
            return edited, trace
        hook = net.layers[d-1].register_forward_hook(edit)
        try:
            direct = net.encode(x)[0][-1][point]
        finally:
            hook.remove()
        actual = variants[:, j*masks.size(2)]
        cmp, ref = net.logits(actual), net.logits(direct)
        torch.testing.assert_close(cmp, ref, atol=2.e-4, rtol=1.e-5)
        max_error = max(max_error, float((cmp-ref).abs().max()))
    return max_error


def scores(net, states, ids, word):
    """Gold log probability and own/other mask-category probability mass, in pp."""
    # states has shape B x depth x category x variant x dimension.
    b, l, c, k, d = states.shape
    gold = ids[word, None, None, None, None].expand(b, l, c, k, 1).reshape(-1, 1)
    group = ids.reshape(8, 8)[None, None, :, None, :].expand(b, l, 8, k, 8).reshape(-1, 8)
    output = []
    for hidden, y, g in zip(states.reshape(-1, d).split(1024), gold.split(1024), group.split(1024), strict=True):
        lp = net.logits(hidden).log_softmax(-1)
        output.append(torch.cat([lp.gather(1, y), lp.gather(1, g).exp().sum(1, keepdim=True)*100.], 1))
    return torch.cat(output).reshape(b, l, c, k, 2)


def measure(net, rows, lex, fractions, depths=DEPTHS):
    ids = torch.tensor(lex['ids'])
    hidden, labels, deltas, energy = [], [], [], []
    for x, col, word in batches(rows, size=48):
        subsets = fractions[:, word % 2].flatten(2, 3)
        clean, altered, sq, h = edited_states(net, x, col, subsets, depths)
        ref = scores(net, clean[:, None, None, None].expand(-1, 1, 8, 1, -1), ids, word)
        alt = scores(net, altered.view(len(x), len(depths), 8, VARIANTS, -1), ids, word)
        diff = ref - alt
        sq = sq.reshape(*diff.shape[:-1])
        # An exactly zero intervention is an identity. Do not count kernel roundoff.
        diff.masked_fill_((sq == 0)[..., None], 0.)
        deltas.append(diff)
        labels.append(word)
        energy.append(sq)
        hidden.append(h)
    return tuple(torch.cat(z) for z in (labels, hidden, deltas, energy))


def summarize(net, values, records, depths=DEPTHS):
    labels, hidden, deltas, energy = values
    averaged = old.noun_means(torch.cat([deltas, energy[..., None]], -1), labels, range(64))
    layers = []
    for j, depth in enumerate(depths):
        a = old.magnitudes(hidden[:, j], net.layers[depth-1].down)
        activity = old.noun_means(a, labels, range(64))
        folds = []
        for idx, row in enumerate(records[j]):
            c, fold = idx % 8, row['fold']
            target, other = old.class_delta(averaged[fold::2, j, c], c)
            t, o = old.class_delta(activity[fold::2], c)
            matched = [0, 1]
            matched[row['strong']] = 2
            outputs = {}
            for name, v in [('target', target), ('other', other), ('specificity', target-other)]:
                outputs[name] = {}
                for arm, k in zip(('raw', 'control', 'matched_selected', 'matched_control'),
                                  (0, 1, *matched), strict=True):
                    ce, mass, sq = v[k].tolist()
                    outputs[name][arm] = dict(ce=ce, mass_pp=mass, residual_energy=sq)
            row['effects'] = outputs
            before = torch.tensor(row['energy'], dtype=torch.float64)
            after = before.clone()
            after[row['strong']] *= row['scale']**2
            torch.testing.assert_close(after[0], after[1], rtol=1.e-10, atol=1.e-14)
            metric = dict(scale=row['scale'], initial_imbalance=row['imbalance'],
                          train_energy_imbalance=float((before[0]-before[1]).abs()/before.mean().clamp_min(1.e-20)),
                          matched_energy=float(after.mean()))
            for arm, key in [('selected', 'selectivity'), ('control', 'control_selectivity')]:
                units = row[arm]
                metric[key] = float(((t[units]-o[units])/(t[units]+o[units]).clamp_min(1.e-20)).mean())
            for k, key in enumerate(('ce', 'mass_pp')):
                metric['raw_'+key] = float(target[0, k])
                metric['adjusted_'+key] = float(target[matched[0], k] - target[matched[1], k])
                metric['adjusted_'+key+'_specificity'] = float((target-other)[matched[0], k]
                                                              - (target-other)[matched[1], k])
                metric['historical_'+key] = float((target-other)[0, k] - (target-other)[1, k])
            held = (target + 7*other)/8
            raw = held[:2, 2]
            metric['held_raw_imbalance'] = float((raw[0]-raw[1]).abs()/raw.mean().clamp_min(1.e-20))
            e = held[matched, 2]
            metric['held_energy_imbalance'] = float((e[0]-e[1]).abs()/e.mean().clamp_min(1.e-20))
            metric['lens_top20'] = row['selected_lens']['top20_hits']
            metric['control_lens_top20'] = row['control_lens']['top20_hits']
            row['metrics'] = metric
            folds.append(metric)
        layers.append(dict(depth=depth, masks=records[j], effective=float(old.participation(a).mean()),
                           h_positive=float((hidden[:, j] > 0).float().mean()), **average(folds)))
    return layers


def average(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0] if k not in ('masks', 'depth')}
