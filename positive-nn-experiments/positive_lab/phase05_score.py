"""Phase 0.5 final-checkpoint validation on v1 and v2. No fitting or test access."""
import argparse
import fcntl
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
import torch.nn.functional as F

from curriculum import loader
from . import phase0_health as health, phase0_evidence as evidence, phase2_qa as qa
from . import phase0_train as base, phase05_readout as readout, progression as p

ROOT = p.RUNS/'phase05'
OUT = ROOT/'scores'
V2 = p.ROOT.parent/'corpus_v2'/'data'
V2_SHA = 'ff7915f9411ccf6f61f5527cd457896b8d04ba34e9309b8a0326e9e62ca82dfd'
SEEDS = (101, 202, 303)
A = ('semi_nonnegative', 'true_transformer')
B = ('nonneg_asym', 'nonneg_cp')


def cells():
    for seed in SEEDS:
        for kind in A:
            yield kind, seed, 'log1p_init', 0.
    for bias in ('log1p_init', 'no_bias'):
        for smoothing in (0., .03):
            for kind in B:
                yield kind, 101, bias, smoothing


def checkpoint(cell):
    kind, seed, bias, smoothing = cell
    if kind in A:
        return base.OUT/f'{kind}_{seed}.pt'
    return readout.path_for(*cell)


def load(cell):
    if cell not in set(cells()):
        raise ValueError('Unexpected experiment')
    if cell[0] in A:
        return base.load(*cell[:2])
    return readout.load(*cell)


def validate_v2():
    if base.digest(V2/'manifest.json') != V2_SHA:
        raise ValueError('v2 manifest mismatch')
    manifest = json.loads((V2/'manifest.json').read_text())
    if not base.digest(p.DATA/'tokenizer.json') == base.digest(V2/'tokenizer.json') == manifest['tokenizer']:
        raise ValueError('Incompatible tokenizers')
    for i in range(1, 5):
        for ext, digest in manifest['parts'][f'val_{i}']['sha256'].items():
            if base.digest(V2/f'val_{i}{ext}') != digest:
                raise ValueError('v2 validation data changed')
    return manifest


def signature():
    paths = [Path(__file__), p.ROOT/'PHASE05.md', Path(qa.__file__), Path(evidence.__file__),
             Path(health.__file__), Path(readout.__file__), Path(base.__file__), Path(loader.__file__),
             p.ROOT/'evidence_check.py', p.ROOT/'context_check.py', p.ROOT/'long_context.py',
             p.ROOT/'social_exam.py', p.ROOT/'qa_exam.py', p.ROOT/'examiner.py', p.ROOT/'final_exam.py']
    return {path.name:base.digest(path) for path in paths}


@lru_cache(None)
def v2_batches():
    m = validate_v2()
    parts = defaultdict(list)
    for i in range(1, 5):
        path = V2/f'val_{i}'
        ids = np.memmap(path.with_suffix('.bin'), dtype='<u2', mode='r')
        with path.with_suffix('.jsonl').open() as f:
            cursor = 0
            for r in map(json.loads, f):
                if (r['stage'],r['split'],r['offset']) != (i, 'val', cursor):
                    raise ValueError('Bad v2 row')
                tokens = ids[cursor:cursor+r['tokens']]
                cursor += len(tokens)
                for x, y in loader.windows(tokens, r['mode'], 128):
                    parts[r['source'], len(x)//8].append((x,y))
            if cursor != len(ids) or cursor != m['parts'][f'val_{i}']['tokens']:
                raise ValueError('Wrong validation count')
    batches = []
    for (name,_), bucket in parts.items():
        for i in range(0,len(bucket),24):
            x, y = loader._pad(bucket[i:i+24])
            batches.append((torch.from_numpy(x),torch.from_numpy(y),name))
    return batches


def divide(sums):
    loss, hits, n = sums
    if n <= 0 or not math.isfinite(loss) or not 0 <= hits <= n:
        raise ValueError('Invalid scoring group')
    return dict(tokens=n, ce=loss/n, ppl=math.exp(loss/n), hits=hits, accuracy=hits/n)


def predict(net, x, y):
    valid = y != loader.IGNORE
    gold = y[valid]
    logits = net.logits(net.encode(x)[0][-1][valid])
    loss = F.cross_entropy(logits, gold, reduction='none', label_smoothing=0.).double()
    return gold, loss, logits.argmax(1) == gold


def add(sums, loss, hits):
    sums[0] += float(loss.sum())
    sums[1] += int(hits.sum())
    sums[2] += len(hits)


@torch.inference_mode()
def transfer(net):
    accum = defaultdict(lambda: [0.,0,0])
    for x,y,name in v2_batches():
        _, loss, hits = predict(net, x, y)
        for key in ('all',name,'prose' if name in ('stories','creative','dialogue') else 'exercises'):
            add(accum[key], loss, hits)
    if accum['all'][2] != 218669 or accum['prose'][2] != 137073:
        raise ValueError('Unexpected v2 sample')
    _, (families, jobs) = prepared_v2()
    qa_metrics = qa.summarize(qa.family_scores(families, qa.predictions(net, jobs)))
    if (qa_metrics['all']['groups'], qa_metrics['all']['n']) != (306,636):
        raise ValueError('Incomplete v2 QA families')
    return dict(language={k:divide(v) for k,v in accum.items()}, qa=qa_metrics)


@lru_cache(None)
def prepared_v2():
    return qa.inputs()


@lru_cache(None)
def prepared_v1():
    return evidence.validation()


@lru_cache(None)
def v1_counts():
    v = sum(np.bincount(np.fromfile(p.DATA/f'train_{i}.bin', dtype='<u2'), minlength=p.VOCAB)
            for i in range(1,5))
    if v.sum() != base.TARGETS:
        raise ValueError('Incomplete frequency counts')
    return torch.from_numpy(v)


@torch.inference_mode()
def breakdown(net, expected_ce):
    batches = health._reference(base.MANIFEST)[0]
    counts = v1_counts()
    totals = defaultdict(lambda: [0.,0,0])
    for x,y,lm in batches:
        gold, loss, hits = predict(net, x, y)
        rare = counts[gold] < 500
        add(totals['all'],loss,hits)
        for key, mask in (('prose',lm), ('exercises',~lm),
                          ('rare',~lm & rare), ('frequent',~lm & ~rare)):
            add(totals[key],loss[mask],hits[mask])
    out = {k:divide(v) for k,v in totals.items()}
    if (out['rare']['tokens'] != 9853 or out['all']['tokens'] != 256834 or
            abs(out['all']['ce']-expected_ce)>1e-6):
        raise ValueError('Validation loss or target mismatch')
    return out


def gates(h, matched):
    return dict(language=h['ppl'] < min(55,h['bigram_ppl']) and h['prose_ppl'] < min(30,h['bigram_prose_ppl']),
                attention=median(h['vo_ranks'][1:]) > 5 and h['delta_ce'] > .25 and h['delta_ce_l3'] > .15,
                context=h['state_rank'] > 10 and h['gain8'] >= .02 and h['prose_gain8'] > 0,
                passage=matched['delta'] > 0 and matched['logp_gain'] > 0)


def validate(row, cell):
    kind, seed, bias, smoothing = cell
    if (row['kind'],row['seed'],row['bias'],row['smoothing']) != cell or row['steps'] != 8102:
        raise ValueError('Mismatched score identity')
    if row['sha256'] != base.digest(checkpoint(cell)) or row['sources'] != signature():
        raise ValueError('Stale checkpoint or scoring code')
    if row['training_targets'] != base.TARGETS or row['manifest'] != [base.MANIFEST,V2_SHA]:
        raise ValueError('Wrong budget or data')
    if row['bias']=='no_bias' and row['bias_range'] != [0.,0.]:
        raise ValueError('Nonzero frozen bias')
    h, matched = row['health'], row['passage']['shuffled']['all']
    if (len(h['vo_ranks']) != 8 or h['targets'] != 256834 or h['suffix8']['control']['gain'] != 0.
            or matched['n'] != 2909 or row['v2']['language']['all']['tokens'] != 218669
            or abs(row['v1']['all']['ce']-h['ce']) > 1.e-6 or row['gates'] != gates(h,matched)):
        raise ValueError('Invalid metrics or decisions')


@torch.inference_mode()
def measure(cell):
    net, rec = load(cell)
    kind, seed, bias, smoothing = cell
    code = signature()
    before = {k:v.clone() for k,v in net.state_dict().items()}
    old = base.OUT/f'{kind}_{seed}.health.json'
    if seed==101 and bias=='log1p_init' and smoothing==0:
        cached = json.loads(old.read_text())
        if (cached['key']['checkpoint_sha256'] != rec['sha256']
                or cached['key']['inputs'] != health._inputs()):
            raise ValueError('Stale baseline health record')
        h = cached['health']
    else:
        h = health.evaluate_v1(net, also_l3=True)
    print(checkpoint(cell).stem, 'v1 PPL', round(h['ppl'],3), 'prose',round(h['prose_ppl'],3),flush=True)
    v1 = breakdown(net, h['ce'])
    v2 = transfer(net)
    passage = evidence.evaluate(net, prepared_v1())
    if any(not torch.equal(v, before[k]) for k,v in net.state_dict().items()):
        raise ValueError('Evaluation changed a model')
    row = dict(kind=kind, seed=seed, bias=bias, smoothing=smoothing, sha256=rec['sha256'],
               sources=code, manifest=[base.MANIFEST,V2_SHA], parameters=rec['parameters'],
               training_targets=rec['history'][-1]['targets'], steps=rec['history'][-1]['step'],
               bias_range=readout.bias_range(net), logit_scale=float(net.temperature)*18 if net.strict else None,
               health=h, v1=v1, v2=v2, passage=passage, gates=gates(h,passage['shuffled']['all']))
    validate(row,cell)
    return row


def path(cell):
    return OUT/(checkpoint(cell).stem+'.json')


def score(cell):
    dest=path(cell)
    with dest.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            row = json.loads(dest.read_text())
            validate(row,cell)
        else:
            row = measure(cell)
            p.write_json(dest,row)
    print(dest.stem, 'v2 prose',round(row['v2']['language']['prose']['ppl'],3), row['gates'],flush=True)


def run(worker, workers, follow):
    if not 0 <= worker < workers:
        raise ValueError('Worker index')
    OUT.mkdir(exist_ok=True, parents=True)
    validate_v2()
    health._inputs()
    todo=list(cells())[worker::workers]
    while todo:
        for cell in list(todo):
            if checkpoint(cell).with_suffix('.json').is_file():
                score(cell)
                todo.remove(cell)
        if not follow or not todo:
            break
        time.sleep(10)
    if todo:
        print('Pending', [checkpoint(c).stem for c in todo])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--follow',action='store_true')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))
