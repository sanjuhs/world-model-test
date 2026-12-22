"""Phase 1.5 supplemental binding check with tied heads 1 and 2 in all layers."""
import fcntl
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import phase15_binding as main
from .progression import write_json

base, track, OUT = main.base, main.track, main.OUT
KIND = 'relu_hybrid_12'


def build():
    # Select the same two key slices as the alternating hybrid's even layers.
    net = main.build('relu_cosine')
    net.kind = KIND
    for layer in net.layers:
        layer.kind = KIND
        layer.tied = (1, 2)
        k = layer.k.detach().chunk(4, dim=1)
        layer.k = nn.Parameter(torch.cat([k[0], k[3]], dim=1))
    return net


def specification(net):
    spec = main.specification(KIND, net)
    for file in (Path(__file__), OUT/'SUPPLEMENT.md'):
        spec['sources'][file.name] = base.digest(file)
    spec['supplemental'] = True
    return spec


def path(step):
    if step not in (track.PASS, track.STEPS):
        raise ValueError(step)
    return OUT/f'{KIND}_{track.SEED}_{step}.pt'


def load(step):
    net = build()
    pt = path(step)
    rec = json.loads(pt.with_suffix('.json').read_text())
    if rec.get('sha256') != base.digest(pt) or rec.get('spec') != specification(net):
        raise ValueError('Changed supplemental binding inputs or weights')
    saved = torch.load(pt, map_location='cpu', weights_only=True)
    if (rec != dict(saved['record'], sha256=rec['sha256'])
            or rec['history'][-1]['step'] != step
            or rec['examples'] != step//track.PASS * base.data.TRAIN_SIZE
            or rec['input_tokens'] != step//track.PASS * base.TRAIN_INPUTS):
        raise ValueError('Invalid supplemental record or budget')
    net.load_state_dict(saved['weights'])
    track.verify_weights(net)
    return net.eval(), rec, saved['optimizer']


def train():
    if path(track.STEPS).with_suffix('.json').exists():
        load(track.STEPS)
        return
    net = build()
    spec = specification(net)
    batches, sha = base.training(track.DATA_SEED)
    if sha != track.DATA_HASH or len(batches) != track.PASS:
        raise ValueError('Unexpected training order')
    opt = torch.optim.AdamW(net.parameters(), lr=base.PEAK_LR, weight_decay=.001)
    history, seen, tokens, elapsed = [], 0, 0, 0.
    if path(track.PASS).with_suffix('.json').exists():
        half, meta, optimizer = load(track.PASS)
        net.load_state_dict(half.state_dict())
        opt.load_state_dict(optimizer)
        history, seen, tokens = meta['history'], meta['examples'], meta['input_tokens']
        elapsed = history[-1]['seconds']
    start = time.monotonic()
    total, n = 0., 0
    for step in range((track.PASS if history else 0)+1, track.STEPS+1):
        ids, lengths, labels = batches[(step-1) % track.PASS]
        opt.param_groups[0]['lr'] = track.learning_rate(step)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(base.predict(net, ids, lengths), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        seen += len(labels)
        tokens += int(lengths.sum())
        n += len(labels)
        total += loss.item()*len(labels)
        if step in (1, 25, track.PASS, track.STEPS) or step % 250 == 0:
            history.append(dict(step=step, examples_in_interval=n, ce=total/n,
                                lr=track.learning_rate(step), seconds=elapsed+time.monotonic()-start))
            print(KIND, history[-1], flush=True)
            write_json(OUT/f'{KIND}_{track.SEED}.progress', history)
            n, total = 0, 0.
        if step in (track.PASS, track.STEPS):
            if spec['sources'] != specification(net)['sources']:
                raise ValueError('Training inputs changed')
            track.verify_weights(net)
            rec = dict(spec=spec, examples=seen, input_tokens=tokens, history=history)
            pt = path(step)
            tmp = pt.with_suffix('.tmp')
            torch.save(dict(record=rec, weights=net.state_dict(),
                            optimizer=opt.state_dict() if step == track.PASS else None), tmp)
            tmp.replace(pt)
            write_json(pt.with_suffix('.json'), dict(rec, sha256=base.digest(pt)))
            load(step)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/f'{KIND}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train()
