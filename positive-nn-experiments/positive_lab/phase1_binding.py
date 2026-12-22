"""Phase 1 binding controls. Keep the Phase 0.5 training and checkpoint code intact."""
import argparse
import fcntl
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import phase05_binding as track
from .progression import RUNS, write_json

base = track.base
OUT = RUNS / 'phase1' / 'binding'
REFERENCES = track.OUT / 'results.json'
REF_HASH = '38df62afae37a3386022d4e893fbdecc5b5468303724e53cb189541e00cadb73'
PARENTS = {'qk_init': 'nonneg_asym', 'semi_prompt': 'semi_nonnegative'}
AUX = .25


def reference_rows():
    if base.digest(REFERENCES) != REF_HASH:
        raise ValueError('Track C reference changed')
    data = json.loads(REFERENCES.read_text())
    return {r['kind']: r for r in data['results']}


def sources():
    files = (Path(__file__), OUT/'PROTOCOL.md')
    return {**track.sources(), **{p.name: base.digest(p) for p in files}}


@torch.no_grad()
def build(kind):
    if kind not in PARENTS:
        raise ValueError(kind)
    net = track.build(PARENTS[kind])
    if kind == 'qk_init':
        for b in net.layers:
            b.free_k.copy_(b.q)
    return net


def qk_deltas(net):
    if not net.strict:
        return []
    if any(b.free_k.data_ptr() == b.q.data_ptr() or b.k is not b.free_k for b in net.layers):
        raise ValueError('Expected independent trainable keys')
    return [float((b.q-b.k).detach().norm()) for b in net.layers]


@torch.inference_mode()
def specification(kind, net):
    parent = PARENTS[kind]
    ref = reference_rows()
    donor = track.build(parent)
    spec = track.specification(parent, donor)
    if ref[parent]['spec'] != spec:
        raise ValueError('Track C initialization or source mismatch')
    info = dict(kind=kind, parent=parent, reference_spec=spec,
                reference_sha256=REF_HASH, sources=sources(),
                initial_sha256=track.fingerprint(net.state_dict()),
                answer_weight=1., prompt_weight=AUX if kind == 'semi_prompt' else 0.)
    if kind == 'qk_init':
        tied = track.build('qk_only')
        if (track.specification('qk_only', tied) != ref['qk_only']['spec']
                or qk_deltas(net) != [0.]*len(net.layers)):
            raise ValueError('Initial Q/K values or reference changed')
        # Match every shared parameter and all logits on a fixed vocabulary sweep.
        common = {k: p for k, p in net.state_dict().items() if not k.endswith('.free_k')}
        if track.fingerprint(common) != track.fingerprint(tied.state_dict()):
            raise ValueError('Changed common weights')
        ids = torch.arange(len(base.data.VOCAB)).reshape(1, -1)
        actual, expected = net(ids), tied(ids)
        if not torch.equal(actual, expected):
            raise ValueError('Initialization logits differ')
        info['initial_logit_max_error'] = float((actual-expected).abs().max())
        info['initial_logit_elements'] = actual.numel()
    elif info['initial_sha256'] != spec['initial_sha256']:
        raise ValueError('Semi initialization changed')
    return info


def objective(net, ids, lengths, labels, prompt_weight):
    states = net.encode(ids)[0][-1]
    last = states[torch.arange(len(ids)), lengths-1]
    answer = F.cross_entropy(net.logits(last), labels)
    if not prompt_weight:
        return answer, answer, answer.new_zeros(()), 0
    # Only the causal prefix up to position t predicts prompt token t+1.
    real = torch.arange(1, ids.shape[1])[None, :] < lengths[:, None]
    gold = ids[:, 1:][real]
    prompt = F.cross_entropy(net.logits(states[:, :-1][real]), gold)
    return answer + prompt_weight*prompt, answer, prompt, gold.numel()


def path(kind, step):
    return OUT / f'{kind}_{track.SEED}_{step}.pt'


def load(kind, step):
    if step not in (track.PASS, track.STEPS):
        raise ValueError('Invalid checkpoint step')
    net = build(kind)
    pt = path(kind, step)
    rec = json.loads(pt.with_suffix('.json').read_text())
    if rec.get('sha256') != base.digest(pt) or rec.get('spec') != specification(kind, net):
        raise ValueError('Changed weights or binding inputs')
    saved = torch.load(pt, weights_only=True, map_location='cpu')
    if rec != dict(saved['record'], sha256=rec['sha256']):
        raise ValueError('Checkpoint record mismatch')
    examples = step//track.PASS * base.data.TRAIN_SIZE
    inputs = step//track.PASS * base.TRAIN_INPUTS
    counts = (examples, inputs, inputs-examples if kind == 'semi_prompt' else 0)
    if (rec['history'][-1]['step'] != step
            or tuple(rec[k] for k in ('examples', 'input_tokens', 'prompt_targets')) != counts):
        raise ValueError('Training budget mismatch')
    net.load_state_dict(saved['weights'])
    track.verify_weights(net)
    delta = qk_deltas(net)
    if delta != rec['qk_l2_deltas'] or any(x <= 0 for x in delta):
        raise ValueError('Expected divergent trained keys')
    return net.eval(), rec, saved['optimizer']


def train(kind):
    if path(kind, track.STEPS).with_suffix('.json').exists():
        load(kind, track.STEPS)
        return
    net = build(kind)
    spec = specification(kind, net)
    batches, sha = base.training(track.DATA_SEED)
    if sha != track.DATA_HASH or len(batches) != track.PASS:
        raise ValueError('Changed training stream')
    if kind == 'qk_init':
        with torch.inference_mode():
            ids = batches[0][0]
            if not torch.equal(net(ids), track.build('qk_only')(ids)):
                raise ValueError('First training batch differs at initialization')
            print('Identical initial logits on all', ids.numel(), 'training batch positions', flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=base.PEAK_LR, weight_decay=.001)
    history, first, elapsed, examples, inputs, targets = [], 0, 0., 0, 0, 0
    if path(kind, track.PASS).with_suffix('.json').exists():
        half, rec, state = load(kind, track.PASS)
        net.load_state_dict(half.state_dict())
        opt.load_state_dict(state)
        history, first, elapsed = rec['history'], track.PASS, rec['history'][-1]['seconds']
        examples, inputs, targets = rec['examples'], rec['input_tokens'], rec['prompt_targets']
    start = time.monotonic()
    loss_a = loss_p = 0.
    n = m = 0
    for step in range(first+1, track.STEPS+1):
        ids, lengths, y = batches[(step-1) % track.PASS]
        lr = track.learning_rate(step)
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        loss, ans, aux, pairs = objective(net, ids, lengths, y, spec['prompt_weight'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        net.constrain()
        inputs += int(lengths.sum())
        examples += len(y)
        targets += pairs
        n += len(y)
        m += pairs
        loss_a += ans.item()*len(y)
        loss_p += aux.item()*pairs
        if step in (1, 25, track.PASS, track.STEPS) or step % 250 == 0:
            delta = qk_deltas(net)
            if any(x <= 0 for x in delta):
                raise ValueError('Q and K failed to separate')
            history.append(dict(step=step, examples=n, answer_ce=loss_a/n,
                                prompt_targets=m, prompt_ce=loss_p/m if m else None,
                                min_qk_l2=min(delta, default=None), lr=lr,
                                seconds=elapsed+time.monotonic()-start))
            print(kind, history[-1], flush=True)
            write_json(OUT/f'{kind}.progress', history)
            loss_a = loss_p = 0.
            n = m = 0
        if step in (track.PASS, track.STEPS):
            if sources() != spec['sources']:
                raise ValueError('Binding source changed during training')
            track.verify_weights(net)
            rec = dict(spec=spec, examples=examples, input_tokens=inputs, prompt_targets=targets,
                       qk_l2_deltas=qk_deltas(net), history=history)
            pt = path(kind, step)
            temp = pt.with_suffix('.tmp')
            torch.save(dict(weights=net.state_dict(), record=rec,
                            optimizer=opt.state_dict() if step == track.PASS else None), temp)
            temp.replace(pt)
            write_json(pt.with_suffix('.json'), dict(rec, sha256=base.digest(pt)))
            load(kind, step)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=PARENTS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/f'{args.kind}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.kind)
