"""Scalar temperature diagnostic on a fixed split of v1 validation only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from curriculum import loader
from . import final_exam as fe, progression as p

OUT = p.RUNS / 'calibration'
GRID = (.5, .625, .75, .875, 1., 1.125, 1.25, 1.5, 2.)
ARMS = ('signed','A','B','C','tied_B','tied_signed')
BATCH, CHUNK = 24, 512


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def group_key(row):
    if row.get('group'):
        return 'assignment/' + row['group']
    if row['source'] == 'tiny':
        return 'story/' + str(row['facts']['source_row'])
    return 'context/' + row['context'] if row['context'] else 'record/' + row['id']


def split(rows):
    """Assign whole groups to exact half-record quotas within each stratum."""
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row['split'] != 'val':
            raise ValueError('Calibration requires validation records')
        strata[row['stage'], row['mode']][group_key(row)].append(row)
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate record')
    count = {k:sum(map(len, g.values())) for k,g in strata.items()}
    odd = sorted(k for k,n in count.items() if n%2)
    extra = set(odd[:len(odd)//2])
    result = {'fit':[], 'score':[]}
    for k, groups in sorted(strata.items()):
        n = count[k]//2 + int(k in extra)
        quota = {'fit':n, 'score':count[k]-n}
        used = Counter()
        order = sorted(groups, key=lambda name:(-len(groups[name]), sha('calibration-v1/'+name)))
        for name in order:
            group = groups[name]
            allowed = [key for key in result if used[key] + len(group) <= quota[key]]
            if not allowed:
                raise ValueError('An assignment group would cross halves')
            side = min(allowed, key=lambda key:used[key])
            result[side].extend(group)
            used[side] += len(group)
    for field in (group_key, lambda r:r['context'], lambda r:r['id']):
        left, right = [{field(r) for r in part if field(r)} for part in result.values()]
        if left & right:
            raise ValueError('Identity crosses calibration boundary')
    return result


def describe(rows):
    ids = sorted(r['id'] for r in rows)
    by = defaultdict(Counter)
    for r in rows:
        b = by[f"{r['stage']}/{r['mode']}"]
        b['records'] += 1
        b['tokens'] += r['tokens']
    return dict(record_sha256=sha('\n'.join(ids)+'\n'), records=len(rows),
                groups=len({group_key(r) for r in rows}), tokens=sum(r['tokens'] for r in rows),
                prose=sum(r['tokens'] for r in rows if r['mode']=='lm'),
                exercises=sum(r['tokens'] for r in rows if r['mode']!='lm'), strata=dict(by))


def batches(rows, parts):
    windows = []
    for r in rows:
        start = r['offset']
        ids = parts[r['stage']][start:start+r['tokens']]
        for x,y in loader.windows(ids,r['mode'],128):
            windows.append((x,y,r['mode']=='lm'))
    windows.sort(key=lambda t:len(t[0]))
    out = []
    for start in range(0,len(windows),BATCH):
        chunk = windows[start:start+BATCH]
        x,y = loader._pad([(a,b) for a,b,_ in chunk])
        mask = np.array([flag for _,_,flag in chunk])[:,None]
        out.append((torch.from_numpy(x),torch.from_numpy(y),
                    torch.from_numpy(np.broadcast_to(mask,y.shape)[y!=loader.IGNORE])))
    return out


def validation(manifest):
    parts, rows = {}, []
    for stage in fe.STAGES:
        stem = loader.DATA / f'val_{stage}'
        parts[stage] = np.memmap(stem.with_suffix('.bin'),mode='r',dtype='<u2')
        offset = 0
        with stem.with_suffix('.jsonl').open() as f:
            for line in f:
                row = json.loads(line)
                if (row['stage'],row['offset']) != (stage,offset):
                    raise ValueError('Unexpected record order')
                offset += row['tokens']
                rows.append(row)
        if offset != len(parts[stage]) or offset != manifest['parts'][stem.name]['tokens']:
            raise ValueError('Validation token mismatch')
    groups = split(rows)
    info = {key:describe(part) for key,part in groups.items()}
    if (info['fit']['records'], info['score']['records'], sum(v['tokens'] for v in info.values())) != (2112,2113,256834):
        raise ValueError('Unexpected split size')
    return info, {key:batches(part, parts) for key,part in groups.items()}


def frequencies(manifest):
    train = (b for i in fe.STAGES for b in loader.batches(i,'train',batch_size=256))
    counts = fe.Counts(train)
    if counts.tokens != manifest['totals']['train']['tokens']:
        raise ValueError('Bigram count mismatch')
    return counts


def bigram_logits(counts, previous):
    # The log denominator is constant within each row and cancels during normalization.
    return torch.from_numpy(np.log(counts.pairs[previous.numpy()] + fe.PRIOR * counts.uni))


def stream(batches, *, net=None, counts=None):
    if (net is None) == (counts is None):
        raise ValueError('Supply one prediction source')
    for x,y,lm in batches:
        valid = y != loader.IGNORE
        hidden = net.encode(x)[0][-1][valid] if net is not None else x[valid]
        gold = y[valid]
        for start in range(0,len(gold),CHUNK):
            sl = slice(start,start+CHUNK)
            scores = net.logits(hidden[sl]) if net is not None else bigram_logits(counts,hidden[sl])
            yield scores, gold[sl], lm[sl]


def choose(losses):
    if not all(math.isfinite(v) for v in losses.values()):
        raise ArithmeticError('Nonfinite temperature loss')
    return min(losses, key=lambda t:(losses[t], abs(t-1), t))


def fit(chunks):
    sums = dict.fromkeys(GRID,0.)
    n = 0
    for logits, gold, _ in chunks:
        n += len(gold)
        for temp in GRID:
            logp = torch.log_softmax(logits if temp==1 else logits/temp, dim=1)
            sums[temp] -= logp.gather(1,gold[:,None]).sum(dtype=torch.float64).item()
    return dict(tokens=n, selected=choose(sums), ce={str(k):v/n for k,v in sums.items()})


class Stats:
    """Per-bin sufficient statistics for prose and exercise tokens."""
    def __init__(self):
        self.data = np.zeros((4,2,10),dtype=np.float64)

    def update(self, logp, top, gold, prose):
        confidence = logp.gather(1,top[:,None]).squeeze(1).double().exp().numpy()
        loss = -logp.gather(1,gold[:,None]).squeeze(1).double().numpy()
        correct = top.eq(gold).numpy()
        bins = np.minimum(9, (confidence*10).astype(np.int64)) + 10*prose.numpy()
        for sums, weights in zip(self.data,(None, loss, correct, confidence)):
            sums += np.bincount(bins,weights=weights,minlength=20).reshape(2,10)

    def metrics(self):
        out = {}
        for name, data in [('all',self.data.sum(axis=1)),('prose',self.data[:,1]),
                           ('exercises',self.data[:,0])]:
            count,loss,hits,prob = data
            n = int(count.sum())
            if not n:
                continue
            ce = float(loss.sum())/n
            out[name] = dict(tokens=n, ce=ce, ppl=math.exp(ce), correct=int(hits.sum()),
                             accuracy=float(hits.sum())/n, mean_confidence=float(prob.sum())/n,
                             ece=float(np.abs(prob-hits).sum())/n,
                             bins=[dict(bin=i, tokens=int(count[i]), correct=int(hits[i]),
                                        probability_mass=float(prob[i])) for i in range(10)])
        return out


def score(chunks, temperature):
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    raw, adjusted = Stats(), Stats()
    for logits, gold, prose in chunks:
        maximum, top = logits.max(dim=1)
        centered = logits - maximum[:,None]
        raw.update(centered.log_softmax(1), top, gold, prose)
        if temperature != 1.:
            scaled = centered / temperature
            scaled_top = scaled.argmax(1)
            if not torch.equal(scaled_top,top):
                raise ArithmeticError('Temperature changed a top-1 token')
            adjusted.update(scaled.log_softmax(1), scaled_top, gold, prose)
    original = raw.metrics()
    return dict(raw=original, calibrated=original if temperature==1. else adjusted.metrics(),
                unchanged_top1=original['all']['tokens'])


@torch.inference_mode()
def measure(parts, *, net=None, counts=None):
    if net is not None:
        net.eval()
        before = {k:t.clone() for k,t in net.state_dict().items()}
    fit_info = fit(stream(parts['fit'], net=net, counts=counts))
    result = score(stream(parts['score'],net=net,counts=counts), fit_info['selected'])
    if net is not None and any(not torch.equal(v,before[k]) for k,v in net.state_dict().items()):
        raise ArithmeticError('Model state changed')
    return dict(fit=fit_info,**result)


def inputs(manifest, signature):
    names = ['tokenizer.json']+[f'{s}_{i}.{ext}' for s in ('val','train') for i in fe.STAGES
                                for ext in ('bin','jsonl')]
    data = {name:fe.sha(loader.DATA/name) for name in names}
    if any(v!=manifest['sha256'][k] for k,v in data.items()):
        raise ValueError('Corpus hash mismatch')
    files = (Path(__file__),p.ROOT/'CALIBRATION.md',p.ROOT/'network.py',p.ROOT/'tied_lm.py',
             Path(p.__file__),Path(fe.__file__),Path(loader.__file__))
    return dict(source_sha256={f.name:fe.sha(f) for f in files}, data_sha256=data,
                manifest_sha256=signature, grid=GRID, torch=str(torch.__version__),
                numpy=np.__version__, prior=fe.PRIOR, alpha=fe.ALPHA, batch=BATCH, chunk=CHUNK)


def cached(context, meta, compute):
    name = meta['model'] + ('_'+str(meta['seed']) if 'seed' in meta else '')
    key = sha(json.dumps([context,meta],sort_keys=True))
    dest = OUT/f'{name}.json'
    if dest.is_file():
        saved = json.loads(dest.read_text())
        if saved['key'] == key:
            print(name, 'cached', flush=True)
            return saved['result']
    result = dict(model=meta, **compute())
    split_info = context['split']
    if result['fit']['tokens'] != split_info['fit']['tokens']:
        raise ValueError('Wrong fitting count')
    for mode in ('prose','exercises','all'):
        expected = split_info['score']['tokens' if mode=='all' else mode]
        if any(result[method][mode]['tokens'] != expected for method in ('raw','calibrated')):
            raise ValueError('Wrong scoring count')
    p.write_json(dest, dict(key=key,result=result))
    print(name, 'T',result['fit']['selected'],'PPL',result['raw']['all']['ppl'],
          'to',result['calibrated']['all']['ppl'],flush=True)
    return result


def comparison(results):
    groups = defaultdict(list)
    for r in results:
        groups[r['model']['model']].append(r)
    bigram, = groups['bigram']
    diff = {}
    for arm in ARMS:
        members = groups[arm]
        if sorted(m['model']['seed'] for m in members) != list(fe.SEEDS):
            raise ValueError(f'Incomplete cohort for {arm}')
        gaps = [mean(m[k]['all']['ce'] for m in members)-bigram[k]['all']['ce']
                for k in ('raw','calibrated')]
        before, after = gaps
        outcome = ('No initial deficit' if before <= 0 else 'Closed' if after <= 0 else
                   'Narrowed' if after < before else 'Widened' if after > before else 'Unchanged')
        diff[arm] = dict(raw=before, calibrated=after, outcome=outcome)
    return diff


def markdown(report):
    blocks = report['inputs']['split']
    results = report['results']
    rows = ['# Can one temperature close the gap to the bigram?', '',
            '## Cross-entropy gap on the scoring half', '',
            'Each value subtracts the bigram loss from the mean loss of the three seeds, in nats per token. '
            'A positive value favors the bigram. Both sides receive their own temperature before the second comparison.', '',
            '| Model | Original gap | Calibrated gap | Outcome |','|---|---:|---:|---|']
    for k,d in report['gap'].items():
        rows.append(f"| {k} | {d['raw']:+.5f} | {d['calibrated']:+.5f} | {d['outcome']} |")
    n = blocks['score']['tokens']
    total = sum(r['unchanged_top1'] for r in results)
    rows += ['', f'Every top-1 prediction stayed identical across {total:,} scoring decisions '
             f'({n:,} tokens for each of {len(results)} predictors). Scaling only redistributes probability. '
             'Perplexity is sensitive to the probabilities assigned to correct tokens even when they rank below first place.',
             '', '## Split and scoring', '',
             '| Half | Records | Assignment or story groups | Prose tokens | Exercise tokens | Total tokens |',
             '|---|---:|---:|---:|---:|---:|']
    for key,b in blocks.items():
        rows.append(f"| {key} | {b['records']:,} | {b['groups']:,} | {b['prose']:,} | {b['exercises']:,} | {b['tokens']:,} |")
    rows += ['', 'Assignments, repeated contexts, stories and their overlapping windows stay on one side. '
             'Loss excludes repeated prefixes and padding. Exercises include the prompts. The scoring half plays no '
             'role in selecting a temperature. This is an exploratory split of the existing validation corpus.', '']
    rows += [f"- {key.capitalize()} record ID SHA-256 `{part['record_sha256']}`" for key,part in blocks.items()]
    rows += ['', '## Perplexity and top-1 accuracy', '',
             'Lower perplexity is better. Each arrow runs from the original to the calibrated value. '
             'T divides the final logits, so values above one flatten the distribution. '
             'A star marks the edge of the fixed grid. No extra search followed.', '',
             '| Model | Seed | T | Overall PPL | Prose PPL | Exercise PPL | Top 1 | Prose top 1 | Exercise top 1 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        m, t = r['model'], r['fit']['selected']
        values = [m['model'],str(m.get('seed','—')),f"{t:g}" + ('★' if t in (GRID[0],GRID[-1]) else '')]
        for k in ('all','prose','exercises'):
            values.append(f"{r['raw'][k]['ppl']:.2f} → {r['calibrated'][k]['ppl']:.2f}")
        values.extend(f"{r['raw'][k]['accuracy']:.2%}" for k in ('all','prose','exercises'))
        rows.append('| '+' | '.join(values)+' |')
    rows += ['', '## Confidence on the scoring half', '',
             'Mean confidence is the probability of the most likely token. Expected calibration error (ECE) '
             'is the token-weighted absolute difference between confidence and accuracy within ten equal-width bins. '
             'A lower ECE need not imply a lower perplexity. The grid minimizes loss on the fitting half.', '',
             '| Model | Seed | Top 1 | Mean confidence | ECE |','|---|---:|---:|---:|---:|']
    for r in results:
        m, b, a = r['model'], r['raw']['all'], r['calibrated']['all']
        rows.append(f"| {m['model']} | {m.get('seed','—')} | {b['accuracy']:.2%} | "
                    f"{b['mean_confidence']:.2%} → {a['mean_confidence']:.2%} | {b['ece']:.2%} → {a['ece']:.2%} |")
    rows += ['', 'A residual gap may reflect errors in which tokens are preferred or confidence changes across contexts. '
             'One global scalar cannot separate these causes. This diagnostic measures next-token probabilities. '
             'It cannot demonstrate improved reasoning or answer accuracy.', '',
             '[Frozen protocol](../../CALIBRATION.md) · [Scores, bins and hashes](scores.json) · [Evaluator](../../calibration.py)', '']
    return '\n'.join(rows)


def run():
    manifest_path = loader.DATA/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    signature = fe.sha(manifest_path)
    models = fe.unlock(manifest,signature,[p.RUNS/'tied64'])
    if len(models) != 18 or {(m['model'],m['seed']) for _,m in models} != {(a,s) for a in ARMS for s in fe.SEEDS}:
        raise fe.Locked('Expected all 18 frozen models')
    context = inputs(manifest,signature)
    context['split'], parts = validation(manifest)
    print(context['split'],flush=True)
    results = [cached(context,dict(model='bigram'),lambda:measure(parts,counts=frequencies(manifest)))]
    for net,meta in models:
        results.append(cached(context,meta,lambda:measure(parts,net=net)))
    report = dict(inputs=context, results=results, gap=comparison(results))
    p.write_json(OUT/'scores.json', report)
    tmp = OUT/'README.part'
    tmp.write_text(markdown(report),encoding='utf8')
    tmp.replace(OUT/'README.md')
    print(OUT/'README.md',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, action='store_true')
    parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/'run.log').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        start = time.monotonic()
        print(f'PID {os.getpid()} started {time.ctime()}',file=lock,flush=True)
        run()
        print(f'Completed {time.ctime()} in {time.monotonic()-start:.1f} seconds',file=lock)
